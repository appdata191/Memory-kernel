# quantum_kernel_rl.py
import math
import random
from collections import deque, namedtuple
import argparse
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

# ===============================
# Utils
# ===============================
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def polyak_update_(target: nn.Module, source: nn.Module, tau: float):
    with torch.no_grad():
        for p_tgt, p in zip(target.parameters(), source.parameters()):
            p_tgt.data.lerp_(p.data, tau)

# ===============================
# Quantum helpers (2-qubit space S ⊗ A)
# ===============================
def kron(a, b): return np.kron(a, b)
def dagger(x): return x.conj().T

I2 = np.eye(2, dtype=np.complex128)
sx = np.array([[0,1],[1,0]], dtype=np.complex128)
sz = np.array([[1,0],[0,-1]], dtype=np.complex128)
sp = np.array([[0,1],[0,0]], dtype=np.complex128)  # sigma+
sm = np.array([[0,0],[1,0]], dtype=np.complex128)  # sigma-

# Lift to S (system) and A (ancilla)
Sx = kron(sx, I2); Sz = kron(sz, I2); Sp = kron(sp, I2); Sm = kron(sm, I2)
Ap = kron(I2, sp); Am = kron(I2, sm)
I4 = kron(I2, I2)

def lindblad_rk4(rho, H, Ls, dt):
    r"""
    One RK4 step for dρ/dt = -i[H,ρ] + Σ (L ρ L† - 0.5 {L†L, ρ})
    """
    def Ldot(r):
        comm = -1j*(H @ r - r @ H)
        dissip = np.zeros_like(r, dtype=np.complex128)
        for L in Ls:
            LdL = dagger(L) @ L
            dissip += L @ r @ dagger(L) - 0.5*(LdL @ r + r @ LdL)
        return comm + dissip

    k1 = Ldot(rho)
    k2 = Ldot(rho + 0.5*dt*k1)
    k3 = Ldot(rho + 0.5*dt*k2)
    k4 = Ldot(rho + dt*k3)
    rho_new = rho + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)
    rho_new = 0.5*(rho_new + dagger(rho_new))  # hermitize
    tr = np.real(np.trace(rho_new))
    if tr != 0.0:
        rho_new /= tr
    return rho_new

def partial_trace_A(rho_SA):
    """ Tr_A(ρ_SA) for 2x2 system (S,A). Return ρ_S (2x2). """
    rho4 = rho_SA.reshape(2, 2, 2, 2)  # S_i, A_k; S_j, A_l
    return np.einsum('ikjk->ij', rho4)

def fidelity_pure(rho, psi):
    """ F = <psi| rho |psi> for pure |psi>. Always return real float. """
    psi = np.asarray(psi, dtype=np.complex128).reshape(-1, 1)
    rho = np.asarray(rho, dtype=np.complex128).reshape(psi.size, psi.size)
    val = (psi.conj().T @ rho @ psi)[0, 0]
    F = float(np.real(val))
    if F < 0.0: F = 0.0
    if F > 1.0: F = 1.0
    return F

# ===============================
# Environment: Non-Markovian Quantum Control (pseudomode)
# ===============================
class QuantumControlEnv:
    """
    Qubit S coupled to a damped ancilla A (pseudomode).
    Dynamics is Markovian on S+A, non-Markovian for S alone after tracing out A.

    Reward (env) at episode end: fidelity(ρ_S(T), |1⟩).
    Observation: zeros (POMDP); encoder uses one-hot of previous action.
    """

    def __init__(self, horizon=20, substeps=5, dt=0.5,
                 wq=1.0, wa=1.0, g=0.3, kappa=0.2, U=1.5,
                 n_actions=5,
                 randomize=False,
                 rand_ranges=None):
        self.horizon = horizon
        self.substeps = substeps
        self.dt = dt
        self._wq0 = wq; self._wa0 = wa; self._g0 = g; self._kappa0 = kappa
        self.wq = wq; self.wa = wa; self.g = g; self.kappa = kappa
        self.U = U
        assert n_actions in (3,5,7,9), "use odd number to include 0"
        self.n_actions = n_actions
        self.grid = np.linspace(-U, U, n_actions)
        self.obs_shape = (1,)
        self.randomize = randomize
        # default randomization ranges
        self.rand_ranges = rand_ranges or dict(
            wq=(0.8, 1.2), wa=(0.8, 1.2), g=(0.2, 0.5), kappa=(0.05, 0.3)
        )
        self.reset()

    def _H(self, u):
        return (self.wq/2.0)*Sz + self.wa*(Ap@Am) + self.g*(Sp@Am + Sm@Ap) + u*Sx

    def reset(self):
        # episode-wise domain randomization (if enabled)
        if self.randomize:
            self.wq = np.random.uniform(*self.rand_ranges['wq'])
            self.wa = np.random.uniform(*self.rand_ranges['wa'])
            self.g = np.random.uniform(*self.rand_ranges['g'])
            self.kappa = np.random.uniform(*self.rand_ranges['kappa'])
        else:
            self.wq, self.wa, self.g, self.kappa = self._wq0, self._wa0, self._g0, self._kappa0

        psi0_S = np.array([[1.0],[0.0]], dtype=np.complex128)
        psi0_A = np.array([[1.0],[0.0]], dtype=np.complex128)
        psi0 = kron(psi0_S, psi0_A)
        self.rho = psi0 @ dagger(psi0)
        self.t = 0
        return np.zeros(self.obs_shape, dtype=np.float32)

    def step(self, a_idx):
        a_idx = int(a_idx)
        u = float(self.grid[a_idx])
        Ht = self._H(u)
        Ls = [np.sqrt(self.kappa)*Am]
        for _ in range(self.substeps):
            self.rho = lindblad_rk4(self.rho, Ht, Ls, self.dt)
        self.t += 1
        done = (self.t >= self.horizon)
        r_env = 0.0
        if done:
            rhoS = partial_trace_A(self.rho)
            ket1 = np.array([[0.0],[1.0]], dtype=np.complex128)
            r_env = fidelity_pure(rhoS, ket1)
        obs = np.zeros(self.obs_shape, dtype=np.float32)
        info = {"u": u}
        return obs, r_env, done, info

# ===============================
# Sanity tests
# ===============================
def sanity_open_loop(horizon=20, substeps=5, dt=0.5):
    env = QuantumControlEnv(horizon=horizon, substeps=substeps, dt=dt, randomize=False)
    env.reset()
    # find a_idx with u=0 robustly
    a_idx = min(range(env.n_actions), key=lambda i: abs(env.grid[i]-0.0))
    done=False; final_fid=None
    while not done:
        _, r_env, done, _ = env.step(a_idx)
        final_fid = r_env
    print("[SANITY] all u=0 -> final fidelity:", final_fid)

def sanity_random_actions(n=50, horizon=20, substeps=5, dt=0.5):
    env = QuantumControlEnv(horizon=horizon, substeps=substeps, dt=dt, randomize=False)
    fids=[]
    for _ in range(n):
        env.reset(); done=False; fid=None
        while not done:
            a = np.random.randint(env.n_actions)
            _, r_env, done, _ = env.step(a)
            fid = r_env
        fids.append(fid)
    print("[SANITY] random policy mean fidelity:", float(np.mean(fids))), print(" min/max:", float(np.min(fids)), float(np.max(fids)))

# ===============================
# Replay Buffer (with history)
# ===============================
Transition = namedtuple('Transition',
                        ('phi_t', 'phi_hist_t', 'phi_hist_tp1', 'a_t', 'r_t', 'phi_tp1', 'done'))

class ReplayBuffer:
    def __init__(self, capacity, W, d_phi):
        self.capacity = capacity; self.buffer = []; self.pos = 0
        self.W = W; self.d_phi = d_phi
    def push(self, phi_t, phi_hist_t, phi_hist_tp1, a_t, r_t, phi_tp1, done):
        data = Transition(phi_t.copy(), phi_hist_t.copy(), phi_hist_tp1.copy(),
                          int(a_t), float(r_t), phi_tp1.copy(), bool(done))
        if len(self.buffer) < self.capacity: self.buffer.append(data)
        else: self.buffer[self.pos] = data
        self.pos = (self.pos + 1) % self.capacity
    def sample(self, batch_size, device):
        batch = random.sample(self.buffer, batch_size)
        phi_t = torch.from_numpy(np.stack([b.phi_t for b in batch], 0)).to(device)
        phi_tp1 = torch.from_numpy(np.stack([b.phi_tp1 for b in batch], 0)).to(device)
        phi_hist_t = torch.from_numpy(np.stack([b.phi_hist_t for b in batch], 0)).to(device)
        phi_hist_tp1 = torch.from_numpy(np.stack([b.phi_hist_tp1 for b in batch], 0)).to(device)
        a_t = torch.tensor([b.a_t for b in batch], dtype=torch.long, device=device)
        r_t = torch.tensor([b.r_t for b in batch], dtype=torch.float32, device=device)
        done = torch.tensor([b.done for b in batch], dtype=torch.float32, device=device)
        return phi_t, phi_hist_t, phi_hist_tp1, a_t, r_t, phi_tp1, done
    def __len__(self): return len(self.buffer)

# ===============================
# Encoder phi(o_t, a_{t-1}) -> one-hot(prev action)
# ===============================
class PhiEncoder:
    def __init__(self, n_actions, d_phi):
        assert d_phi == n_actions, "d_phi must equal n_actions"
        self.n_actions = n_actions; self.d_phi = d_phi
    def reset(self): pass
    def encode(self, obs, a_prev):
        v = np.zeros((self.d_phi,), dtype=np.float32)
        if a_prev is not None: v[a_prev] = 1.0
        return v

# ===============================
# Memory Kernel generated by MLP
# ===============================
class MemoryKernelMLP(nn.Module):
    def __init__(self, d_phi: int, W: int, hidden=64, num_freqs=4):
        super().__init__()
        self.W = W; self.d_phi = d_phi
        ks = torch.arange(1, W + 1, dtype=torch.float32)
        k_norm = ks / float(W)
        feats = [k_norm.unsqueeze(1), ks.log().unsqueeze(1)]
        for i in range(num_freqs):
            f = 2.0 ** i
            feats += [torch.sin(f*math.pi*k_norm).unsqueeze(1),
                      torch.cos(f*math.pi*k_norm).unsqueeze(1)]
        xk = torch.cat(feats, dim=1)    # (W, in_dim)
        self.register_buffer('xk', xk)  # moves with device
        in_dim = xk.shape[1]
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, d_phi)
        )
    def get_K(self): return self.mlp(self.xk)  # (W, d_phi)
    def forward(self, phi_hist):               # (B,W,d_phi)
        K = self.get_K()
        return torch.einsum('wd,bwd->bd', K, phi_hist)

# ===============================
# Q-Networks
# ===============================
class QNet(nn.Module):
    def __init__(self, d_phi, d_mem, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_phi + d_mem, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, n_actions)
        )
    def forward(self, phi_t, m_t):
        return self.net(torch.cat([phi_t, m_t], dim=-1))

class QNetNoMem(nn.Module):
    def __init__(self, d_phi, n_actions):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_phi, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, n_actions)
        )
    def forward(self, phi_t): return self.net(phi_t)

# ===============================
# Evaluation (epsilon=0) on a separate randomized env
# ===============================
@torch.no_grad()
def evaluate(eval_env_cfg, enc, qnet, mem, W, device, episodes=10, no_memory=False):
    def act(phi_t, phi_hist_t):
        pt = torch.from_numpy(phi_t).unsqueeze(0).to(device)
        if not no_memory:
            pht = torch.from_numpy(phi_hist_t).unsqueeze(0).to(device)
            m = mem(pht); q = qnet(pt, m)
        else:
            q = qnet(pt)
        return int(q.argmax(-1).item())

    succ = 0; avg_fid = 0.0; avg_nonzero = 0.0
    for _ in range(episodes):
        env = QuantumControlEnv(**eval_env_cfg)  # fresh randomized env per ep
        o = env.reset(); enc.reset(); done=False
        phi_deque = deque(maxlen=W)
        a_prev=None
        phi_t = enc.encode(o, a_prev)
        phi_deque.append(np.zeros_like(phi_t))
        used_nonzero = 0
        while not done:
            hist = list(phi_deque)
            if len(hist) < W:
                hist = [np.zeros_like(phi_t)]*(W-len(hist)) + hist
            phi_hist_t = np.stack(hist[-W:], 0)
            a = act(phi_t, phi_hist_t)
            o, r_env, done, info = env.step(a)
            if info['u'] != 0.0: used_nonzero += 1
            phi_deque.append(phi_t)
            phi_t = enc.encode(o, a_prev=a)
            final_fid = r_env
        avg_fid += final_fid
        avg_nonzero += used_nonzero
        if final_fid >= 0.9: succ += 1
    return succ/episodes, avg_fid/episodes, avg_nonzero/episodes

# ===============================
# Training Loop
# ===============================
def train(args):
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')

    # Train env with randomization (can toggle)
    env = QuantumControlEnv(horizon=args.horizon, substeps=args.substeps, dt=args.dt,
                            wq=args.wq, wa=args.wa, g=args.g, kappa=args.kappa,
                            U=args.U, n_actions=args.n_actions,
                            randomize=args.randomize_train)
    n_actions = env.n_actions

    # Separate eval env config (randomized by default)
    eval_env_cfg = dict(
        horizon=args.horizon, substeps=args.substeps, dt=args.dt,
        wq=args.wq, wa=args.wa, g=args.g, kappa=args.kappa,
        U=args.U, n_actions=args.n_actions,
        randomize=args.randomize_eval
    )

    # Encoder dims (one-hot prev action)
    d_phi = n_actions
    enc = PhiEncoder(n_actions=n_actions, d_phi=d_phi)

    # Models
    if not args.no_memory:
        mem = MemoryKernelMLP(d_phi=d_phi, W=args.W, hidden=args.k_hidden, num_freqs=args.k_freqs).to(device)
        mem_tgt = MemoryKernelMLP(d_phi=d_phi, W=args.W, hidden=args.k_hidden, num_freqs=args.k_freqs).to(device)
        mem_tgt.load_state_dict(mem.state_dict())
        qnet = QNet(d_phi=d_phi, d_mem=d_phi, n_actions=n_actions).to(device)
        qnet_tgt = QNet(d_phi=d_phi, d_mem=d_phi, n_actions=n_actions).to(device)
    else:
        mem = None; mem_tgt = None
        qnet = QNetNoMem(d_phi=d_phi, n_actions=n_actions).to(device)
        qnet_tgt = QNetNoMem(d_phi=d_phi, n_actions=n_actions).to(device)
    qnet_tgt.load_state_dict(qnet.state_dict())

    # Optimizer
    if not args.no_memory:
        opt = Adam([{'params': qnet.parameters(), 'lr': args.lr_q},
                    {'params': mem.parameters(),  'lr': args.lr_k, 'weight_decay': args.wd_k}])
    else:
        opt = Adam(qnet.parameters(), lr=args.lr_q)

    # Replay
    buf = ReplayBuffer(capacity=args.replay, W=args.W, d_phi=d_phi)

    eps = args.eps_start; eps_decay_steps = max(1, args.eps_decay_steps)
    global_step = 0
    returns_env, returns_shaped = [], []

    for ep in range(args.episodes):
        obs = env.reset(); enc.reset(); done=False
        phi_deque = deque(maxlen=args.W)

        a_prev = None
        phi_t = enc.encode(obs, a_prev)
        phi_deque.append(np.zeros_like(phi_t))

        ep_env = 0.0; ep_shaped = 0.0
        # progressive penalty counter (number of non-zero pulses so far)
        nz_used = 0

        while not done:
            # history
            hist = list(phi_deque)
            if len(hist) < args.W:
                hist = [np.zeros_like(phi_t)]*(args.W-len(hist)) + hist
            phi_hist_t = np.stack(hist[-args.W:], 0)

            # ε-greedy
            with torch.no_grad():
                pt = torch.from_numpy(phi_t).unsqueeze(0).to(device)
                if not args.no_memory:
                    pht = torch.from_numpy(phi_hist_t).unsqueeze(0).to(device)
                    m = mem(pht); qvals = qnet(pt, m)
                else:
                    qvals = qnet(pt)
                a_greedy = int(qvals.argmax(-1).item())
            a = random.randrange(n_actions) if random.random() < eps else a_greedy

            # env step
            obs2, r_env, done, info = env.step(a)

            # Shaping: progressive penalty on non-zero controls
            r_pen = 0.0
            if info['u'] != 0.0:
                nz_used += 1
                k = nz_used  # 1-based
                if args.penalty_mode == 'exp':
                    per = args.penalty_key_base * (args.penalty_exp_gamma ** (k-1))
                else:
                    per = args.penalty_key_base + args.penalty_key_growth * (k-1)
                r_pen += per
            r = r_env + r_pen

            ep_env += r_env; ep_shaped += r

            # next φ/history
            phi_tp1 = enc.encode(obs2, a_prev=a)
            hist_tp1 = list(phi_deque) + [phi_t]
            if len(hist_tp1) < args.W:
                hist_tp1 = [np.zeros_like(phi_t)]*(args.W-len(hist_tp1)) + hist_tp1
            phi_hist_tp1 = np.stack(hist_tp1[-args.W:], 0)

            # store
            buf.push(phi_t, phi_hist_t, phi_hist_tp1, a, r, phi_tp1, done)

            phi_deque.append(phi_t); phi_t = phi_tp1
            global_step += 1

            # eps schedule
            if eps > args.eps_end:
                eps -= (args.eps_start - args.eps_end) / eps_decay_steps
                if eps < args.eps_end: eps = args.eps_end

            # train
            if len(buf) >= args.batch and global_step % args.train_every == 0:
                phi_t_b, phi_hist_t_b, phi_hist_tp1_b, a_t_b, r_t_b, phi_tp1_b, done_b = buf.sample(args.batch, device)
                if not args.no_memory:
                    m_t_b = mem(phi_hist_t_b); q_all = qnet(phi_t_b, m_t_b)
                else:
                    q_all = qnet(phi_t_b)
                q_a = q_all.gather(1, a_t_b.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    if not args.no_memory:
                        m_tp1_b = mem_tgt(phi_hist_tp1_b)
                        if args.double:
                            a_star = qnet(phi_tp1_b, m_tp1_b).argmax(1, keepdim=True)
                            q_next = qnet_tgt(phi_tp1_b, m_tp1_b).gather(1, a_star).squeeze(1)
                        else:
                            q_next = qnet_tgt(phi_tp1_b, m_tp1_b).max(1).values
                    else:
                        if args.double:
                            a_star = qnet(phi_tp1_b).argmax(1, keepdim=True)
                            q_next = qnet_tgt(phi_tp1_b).gather(1, a_star).squeeze(1)
                        else:
                            q_next = qnet_tgt(phi_tp1_b).max(1).values
                    y = r_t_b + args.gamma * (1.0 - done_b) * q_next

                loss = F.mse_loss(q_a, y)
                opt.zero_grad(); loss.backward()
                if not args.no_memory:
                    nn.utils.clip_grad_norm_(list(qnet.parameters()) + list(mem.parameters()), args.grad_clip)
                else:
                    nn.utils.clip_grad_norm_(list(qnet.parameters()), args.grad_clip)
                opt.step()
                polyak_update_(qnet_tgt, qnet, tau=args.tau)
                if not args.no_memory: polyak_update_(mem_tgt, mem, tau=args.tau)

        returns_env.append(ep_env); returns_shaped.append(ep_shaped)

        # logging
        if (ep+1) % args.log_every == 0:
            avg50_env = float(np.mean(returns_env[-50:])) if len(returns_env)>=1 else 0.0
            avg50_shp = float(np.mean(returns_shaped[-50:])) if len(returns_shaped)>=1 else 0.0
            print(f"Episode {ep+1:5d} | env_ret: {ep_env:.3f} | shaped_ret: {ep_shaped:.3f} "
                  f"| avg50_env: {avg50_env:.3f} | avg50_shaped: {avg50_shp:.3f} | eps: {eps:.3f}")

        # eval on separate env
        if (ep+1) % args.eval_every == 0:
            succ, fid, avg_nz = evaluate(eval_env_cfg, enc, qnet, (mem if not args.no_memory else None),
                                         args.W, device, episodes=args.eval_episodes, no_memory=args.no_memory)
            print(f"[EVAL {ep+1}] success_rate={succ:.2f} | avg_fidelity={fid:.3f} | avg_nonzero_controls={avg_nz:.2f}")

    # plots (optional)
    try:
        import matplotlib.pyplot as plt
        xs = np.arange(1,len(returns_env)+1)
        plt.figure()
        plt.plot(xs, returns_env, label='env return (final fidelity)')
        plt.plot(xs, returns_shaped, label='shaped return')
        plt.xlabel('Episode'); plt.ylabel('Return')
        plt.legend(); plt.tight_layout()
        plt.savefig('qc_learning_curve.png'); print("Saved qc_learning_curve.png")

        if not args.no_memory:
            with torch.no_grad():
                K = mem.get_K().detach().cpu().numpy()
            plt.figure()
            for j in range(K.shape[1]):
                plt.plot(np.arange(1,K.shape[0]+1), K[:,j], label=f'feat {j}')
            plt.xlabel('Lag k'); plt.ylabel('K weight')
            plt.title('Kernel (MLP-generated) over lag'); plt.legend(); plt.tight_layout()
            plt.savefig('qc_kernel.png'); print("Saved qc_kernel.png")
    except Exception as e:
        print("Plotting skipped:", e)

# ===============================
# CLI
# ===============================
def main():
    parser = argparse.ArgumentParser()
    # Env base params
    parser.add_argument('--horizon', type=int, default=20)
    parser.add_argument('--substeps', type=int, default=5)
    parser.add_argument('--dt', type=float, default=0.5)
    parser.add_argument('--wq', type=float, default=1.0)
    parser.add_argument('--wa', type=float, default=1.0)
    parser.add_argument('--g', type=float, default=0.3)
    parser.add_argument('--kappa', type=float, default=0.2)
    parser.add_argument('--U', type=float, default=1.5)
    parser.add_argument('--n_actions', type=int, default=5)

    # Domain randomization toggles
    parser.add_argument('--randomize_train', action='store_true', help='domain randomization during training')
    parser.add_argument('--randomize_eval', action='store_true', help='domain randomization during evaluation')

    # Training
    parser.add_argument('--episodes', type=int, default=800)
    parser.add_argument('--W', type=int, default=16)
    parser.add_argument('--replay', type=int, default=50000)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--gamma', type=float, default=0.98)
    parser.add_argument('--lr_q', type=float, default=3e-4)
    parser.add_argument('--lr_k', type=float, default=1e-4)
    parser.add_argument('--wd_k', type=float, default=0.0)
    parser.add_argument('--tau', type=float, default=0.01)
    parser.add_argument('--train_every', type=int, default=1)
    parser.add_argument('--grad_clip', type=float, default=1.0)
    parser.add_argument('--eps_start', type=float, default=1.0)
    parser.add_argument('--eps_end', type=float, default=0.05)
    parser.add_argument('--eps_decay_steps', type=int, default=10000)
    parser.add_argument('--log_every', type=int, default=50)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--double', action='store_true')
    parser.add_argument('--no_memory', action='store_true')

    # Eval
    parser.add_argument('--eval_every', type=int, default=100)
    parser.add_argument('--eval_episodes', type=int, default=10)

    # Kernel-MLP
    parser.add_argument('--k_hidden', type=int, default=64)
    parser.add_argument('--k_freqs', type=int, default=4)

    # Progressive penalties (on non-zero controls)
    parser.add_argument('--penalty_mode', choices=['linear','exp'], default='linear')
    parser.add_argument('--penalty_key_base', type=float, default=-0.05)
    parser.add_argument('--penalty_key_growth', type=float, default=-0.10)
    parser.add_argument('--penalty_exp_gamma', type=float, default=2.0)

    # Sanity toggles
    parser.add_argument('--sanity_open_loop', action='store_true')
    parser.add_argument('--sanity_random', action='store_true')

    args = parser.parse_args()

    # Run sanity tests if requested
    if args.sanity_open_loop:
        sanity_open_loop(horizon=args.horizon, substeps=args.substeps, dt=args.dt)
        return
    if args.sanity_random:
        sanity_random_actions(n=50, horizon=args.horizon, substeps=args.substeps, dt=args.dt)
        return

    train(args)

if __name__ == '__main__':
    main()
