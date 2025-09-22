# quantum_kernel_potential_mc_budget.py
import math, random, argparse, os
from collections import deque, namedtuple
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

# Ở đầu file (sau imports torch)
try:
    from torch.func import functional_call   # PyTorch >= 2.0
except Exception:
    # fallback cho phiên bản cũ
    from torch.nn.utils.stateless import functional_call


# ============================================================
# Utils
# ============================================================
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def polyak_update_(target: nn.Module, source: nn.Module, tau: float):
    with torch.no_grad():
        for p_tgt, p in zip(target.parameters(), source.parameters()):
            p_tgt.data.lerp_(p.data, tau)

def ensure_dir(path):
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

# ============================================================
# Linear algebra helpers (numpy)
# ============================================================
def kron(a, b): return np.kron(a, b)
def dagger(x): return x.conj().T

def fidelity_pure(rho, psi):
    psi = np.asarray(psi, dtype=np.complex128).reshape(-1,1)
    rho = np.asarray(rho, dtype=np.complex128)
    val = (psi.conj().T @ rho @ psi)[0,0]
    F = float(np.real(val))
    return float(min(1.0, max(0.0, F)))

def lindblad_rk4(rho, H, Ls, dt):
    """One RK4 step for dρ/dt = -i[H,ρ] + Σ (L ρ L† - 0.5 {L†L, ρ})"""
    def Ldot(x):
        comm = -1j * (H @ x - x @ H)
        dissip = np.zeros_like(x, dtype=np.complex128)
        for L in Ls:
            LdL = dagger(L) @ L
            dissip += L @ x @ dagger(L) - 0.5 * (LdL @ x + x @ LdL)
        return comm + dissip

    k1 = Ldot(rho)
    k2 = Ldot(rho + 0.5 * dt * k1)
    k3 = Ldot(rho + 0.5 * dt * k2)
    k4 = Ldot(rho + dt * k3)

    rho_new = rho + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    rho_new = 0.5 * (rho_new + dagger(rho_new))  # hermitize
    tr = float(np.real(np.trace(rho_new)))
    if tr != 0.0:
        rho_new /= tr
    return rho_new

# ============================================================
# Pauli & ladder
# ============================================================
I2 = np.eye(2, dtype=np.complex128)
sx = np.array([[0,1],[1,0]], dtype=np.complex128)
sz = np.array([[1,0],[0,-1]], dtype=np.complex128)
sp = np.array([[0,1],[0,0]], dtype=np.complex128)
sm = np.array([[0,0],[1,0]], dtype=np.complex128)

# Lifted ops: S1 ⊗ S2 ⊗ A1 ⊗ A2
def op_S1(op):  return kron(kron(kron(op, I2), I2), I2)
def op_S2(op):  return kron(kron(kron(I2, op), I2), I2)
def op_A1(op):  return kron(kron(kron(I2, I2), op), I2)
def op_A2(op):  return kron(kron(kron(I2, I2), I2), op)

I16 = kron(kron(kron(I2, I2), I2), I2)

S1x = op_S1(sx); S1z = op_S1(sz); S1p = op_S1(sp); S1m = op_S1(sm)
S2x = op_S2(sx); S2z = op_S2(sz); S2p = op_S2(sp); S2m = op_S2(sm)
A1p = op_A1(sp); A1m = op_A1(sm)
A2p = op_A2(sp); A2m = op_A2(sm)

# ============================================================
# Partial trace
# ============================================================
def partial_trace_generic(rho, dims, keep):
    """
    rho: (N,N), N = prod(dims). Keep subset 'keep', trace rest.
    """
    dims = list(dims)
    keep_set = set(keep)
    m = len(dims)
    N = int(np.prod(dims))
    assert rho.shape == (N, N)
    t = rho.reshape(*(dims + dims))
    for i in range(m - 1, -1, -1):
        if i not in keep_set:
            t = np.trace(t, axis1=i, axis2=m + i)
            dims.pop(i)
            m -= 1
    d_kept = int(np.prod(dims)) if dims else 1
    return t.reshape(d_kept, d_kept)

def pop_11_of_S(rho_full):
    """P(|11> on S1,S2) after tracing out A1,A2"""
    rhoS = partial_trace_generic(rho_full, dims=[2,2,2,2], keep=(0,1))
    e1 = np.array([0,1], dtype=np.complex128).reshape(-1,1)
    psi11 = kron(e1, e1)
    return fidelity_pure(rhoS, psi11)

# ============================================================
# Environment: 2Q + 2 Ancilla
# ============================================================
class QuantumControlEnv2Q:
    """
    Two system qubits S1,S2, each coupled to a damped ancilla A1,A2.
    Reward (env) at episode end: fidelity(ρ_S(T), |11>).
    Observation: zeros (blind).
    Action: discrete grid for u1 S1x and u2 S2x (Cartesian).
    """
    def __init__(self, horizon=30, substeps=5, dt=0.25,
                 w1=1.0, w2=1.0, wa1=1.0, wa2=1.0,
                 g1=0.25, g2=0.25, kappa1=0.15, kappa2=0.15,
                 J=0.15,
                 U1=0.8, U2=0.8, n_actions1=5, n_actions2=5,
                 randomize=False, rand_ranges=None):
        self.horizon=horizon; self.substeps=substeps; self.dt=dt
        self._defaults = dict(w1=w1,w2=w2,wa1=wa1,wa2=wa2,g1=g1,g2=g2,kappa1=kappa1,kappa2=kappa2,J=J)
        self.randomize = randomize
        self.rand_ranges = rand_ranges or dict(
            w1=(0.8,1.2), w2=(0.8,1.2), wa1=(0.8,1.2), wa2=(0.8,1.2),
            g1=(0.15,0.4), g2=(0.15,0.4),
            kappa1=(0.05,0.25), kappa2=(0.05,0.25),
            J=(0.05,0.25)
        )
        self.U1=U1; self.U2=U2
        assert n_actions1%2==1 and n_actions2%2==1
        self.n1=n_actions1; self.n2=n_actions2
        self.grid1 = np.linspace(-U1, U1, n_actions1)
        self.grid2 = np.linspace(-U2, U2, n_actions2)
        self.n_actions = self.n1*self.n2
        self.zero_action_idx = self.n2*(self.n1//2) + (self.n2//2)  # (u1=0,u2=0)
        self.obs_shape=(1,)
        self.reset()

    def _rand_param(self, key):
        lo, hi = self.rand_ranges[key]
        return float(np.random.uniform(lo,hi))

    def reset(self):
        if self.randomize:
            for k in self._defaults:
                setattr(self, k, self._rand_param(k))
        else:
            for k,v in self._defaults.items():
                setattr(self, k, v)
        ket0 = np.array([[1.0],[0.0]], dtype=np.complex128)
        psi0 = kron(kron(kron(ket0, ket0), ket0), ket0)
        self.rho = psi0 @ dagger(psi0)
        self.t = 0
        return np.zeros(self.obs_shape, dtype=np.float32)

    def _H(self, u1, u2):
        H_loc = 0.5*self.w1*S1z + 0.5*self.w2*S2z + self.wa1*(A1p@A1m) + self.wa2*(A2p@A2m)
        H_coup = self.g1*(S1p@A1m + S1m@A1p) + self.g2*(S2p@A2m + S2m@A2p)
        H_qq   = self.J*(S1p@S2m + S1m@S2p)
        H_ctrl = u1*S1x + u2*S2x
        return H_loc + H_coup + H_qq + H_ctrl

    def _decode_action(self, a_idx):
        i = a_idx // self.n2
        j = a_idx %  self.n2
        return float(self.grid1[i]), float(self.grid2[j])

    def step(self, a_idx:int):
        u1,u2 = self._decode_action(int(a_idx))
        Ht = self._H(u1,u2)
        Ls = [np.sqrt(self.kappa1)*A1m, np.sqrt(self.kappa2)*A2m]
        for _ in range(self.substeps):
            self.rho = lindblad_rk4(self.rho, Ht, Ls, self.dt)
        self.t += 1
        done = (self.t >= self.horizon)
        r_env = 0.0
        if done:
            r_env = pop_11_of_S(self.rho)
        obs = np.zeros(self.obs_shape, dtype=np.float32)
        info = {"u1":u1, "u2":u2}
        return obs, r_env, done, info

# ============================================================
# Replay Buffer (with history)
# ============================================================
Transition = namedtuple('Transition',
    ('phi_t','phi_hist_t','phi_hist_tp1','a_t','r_env','phi_tp1','done'))

class ReplayBuffer:
    def __init__(self, capacity, W, d_phi):
        self.capacity=capacity; self.buffer=[]; self.pos=0
        self.W=W; self.d_phi=d_phi
        self.last_phi_seq = None
        self.last_final_fid = None
    def push(self, *data):
        if len(self.buffer) < self.capacity: self.buffer.append(data)
        else: self.buffer[self.pos] = data
        self.pos = (self.pos+1) % self.capacity
    def sample(self, batch_size, device):
        batch_size = min(batch_size, len(self.buffer))
        batch = random.sample(self.buffer, batch_size)
        stack = lambda idx: torch.from_numpy(np.stack([b[idx] for b in batch],0)).to(device)
        phi_t = stack(0)
        phi_hist_t = stack(1)
        phi_hist_tp1 = stack(2)
        a_t = torch.tensor([b[3] for b in batch], dtype=torch.long, device=device)
        r_env = torch.tensor([b[4] for b in batch], dtype=torch.float32, device=device)
        phi_tp1 = stack(5)
        done = torch.tensor([b[6] for b in batch], dtype=torch.float32, device=device)
        return phi_t, phi_hist_t, phi_hist_tp1, a_t, r_env, phi_tp1, done
    def __len__(self): return len(self.buffer)

# ============================================================
# Encoders & Nets
# ============================================================
class PhiEncoder:
    """one-hot of previous joint action"""
    def __init__(self, n_actions, d_phi):
        assert d_phi == n_actions
        self.n_actions=n_actions; self.d_phi=d_phi
    def reset(self): pass
    def encode(self, obs, a_prev):
        v = np.zeros((self.d_phi,), dtype=np.float32)
        if a_prev is not None: v[int(a_prev)] = 1.0
        return v

class MemoryKernelMLP(nn.Module):
    def __init__(self, d_phi: int, W: int, hidden=128, num_freqs=6):
        super().__init__()
        self.W=W; self.d_phi=d_phi
        ks = torch.arange(1, W+1, dtype=torch.float32)
        k_norm = ks / float(W)
        feats = [k_norm.unsqueeze(1), ks.log().unsqueeze(1)]
        for i in range(num_freqs):
            f = 2.0**i
            feats += [torch.sin(f*math.pi*k_norm).unsqueeze(1),
                      torch.cos(f*math.pi*k_norm).unsqueeze(1)]
        xk = torch.cat(feats, dim=1)
        self.register_buffer('xk', xk)
        in_dim = xk.shape[1]
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, d_phi)
        )
    def get_K(self): return self.mlp(self.xk)  # (W,d_phi)
    def forward(self, phi_hist):               # (B,W,d_phi)
        K = self.get_K()
        return torch.einsum('wd,bwd->bd', K, phi_hist)

class PotentialNet(nn.Module):
    """Φ(h_t) ∈ (0,1). Input: flattened (W,d_phi)"""
    def __init__(self, d_phi, W, hidden=128):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(W*d_phi, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1), nn.Sigmoid()
        )
        self.W=W; self.d_phi=d_phi
    def forward(self, phi_hist): # (B,W,d_phi)
        x = phi_hist.reshape(phi_hist.size(0), -1)
        return self.backbone(x).squeeze(-1)  # (B,)

class QNet(nn.Module):
    """
    QNet nhận phi_t (d_phi), optional mem m_t (d_mem=d_phi), và scalar Φ_t (1).
    Input dim = d_phi (+ d_mem) + 1.
    """
    def __init__(self, d_phi, use_memory: bool, n_actions: int):
        super().__init__()
        d_mem = d_phi if use_memory else 0
        in_dim = d_phi + d_mem + 1
        self.use_memory = use_memory
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU()
        )
        self.head = nn.Linear(256, n_actions)
    def forward(self, phi_t, pot_scalar, m_t=None):
        if self.use_memory:
            x = torch.cat([phi_t, m_t, pot_scalar], dim=-1)
        else:
            x = torch.cat([phi_t, pot_scalar], dim=-1)
        return self.head(self.trunk(x))

# ============================================================
# Evaluation (ε=0) + hard budget
# ============================================================
@torch.no_grad()
def evaluate(eval_env_cfg, enc, qnet, mem, pot_tgt, W, device, episodes=10, use_memory=True, max_pulses=None):
    def act(phi_t, phi_hist_t, pulses_used, zero_idx):
        pt = torch.from_numpy(phi_t).unsqueeze(0).to(device)       # (1,d_phi)
        pht = torch.from_numpy(phi_hist_t).unsqueeze(0).to(device) # (1,W,d_phi)
        pot = pot_tgt(pht).unsqueeze(-1)                           # (1,1)
        if max_pulses is not None and pulses_used >= max_pulses:
            return zero_idx
        if use_memory:
            m = mem(pht); q = qnet(pt, pot, m)
        else:
            q = qnet(pt, pot, None)
        return int(q.argmax(-1).item())

    succ=0; avg_fid=0.0; avg_nz=0.0
    for _ in range(episodes):
        env = QuantumControlEnv2Q(**eval_env_cfg)
        o = env.reset(); enc.reset(); done=False
        phi_deque = deque(maxlen=W)
        a_prev=None
        phi_t = enc.encode(o, a_prev)
        phi_deque.append(np.zeros_like(phi_t))
        used_nonzero = 0
        final_fid = 0.0
        while not done:
            hist = list(phi_deque)
            if len(hist)<W: hist = [np.zeros_like(phi_t)]*(W-len(hist)) + hist
            phi_hist_t = np.stack(hist[-W:],0)
            a = act(phi_t, phi_hist_t, used_nonzero, env.zero_action_idx)
            o, r_env, done, info = env.step(a)
            if info['u1']!=0.0 or info['u2']!=0.0: used_nonzero += 1
            phi_deque.append(phi_t)
            phi_t = enc.encode(o, a_prev=a)
            final_fid = r_env
        avg_fid += final_fid
        avg_nz += used_nonzero
        if final_fid >= 0.9: succ += 1
    return succ/episodes, avg_fid/episodes, avg_nz/episodes

# ============================================================
# Sanity: open-loop (u=0)
# ============================================================
def sanity_open_loop(horizon=30, substeps=5, dt=0.25,
                     w1=1.0, w2=1.0, wa1=1.0, wa2=1.0,
                     g1=0.25, g2=0.25, kappa1=0.15, kappa2=0.15, J=0.15):
    env = QuantumControlEnv2Q(horizon=horizon, substeps=substeps, dt=dt,
                              w1=w1, w2=w2, wa1=wa1, wa2=wa2,
                              g1=g1, g2=g2, kappa1=kappa1, kappa2=kappa2,
                              J=J, U1=0.8, U2=0.8, n_actions1=3, n_actions2=3, randomize=False)
    a0 = env.zero_action_idx
    o = env.reset(); done=False; F=None
    while not done:
        o, r_env, done, _ = env.step(a0)
        F = r_env
    print(f"[SANITY u=0] final fidelity baseline: {F:.3f}")

# ============================================================
# ======== TRAINING (non-meta; giữ nguyên phong cách cũ) ======
# ============================================================
def train(args):
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    ensure_dir(args.outdir)

    env = QuantumControlEnv2Q(horizon=args.horizon, substeps=args.substeps, dt=args.dt,
                              w1=args.w1, w2=args.w2, wa1=args.wa1, wa2=args.wa2,
                              g1=args.g1, g2=args.g2, kappa1=args.kappa1, kappa2=args.kappa2,
                              J=args.J, U1=args.U1, U2=args.U2,
                              n_actions1=args.n_actions1, n_actions2=args.n_actions2,
                              randomize=args.randomize_train)
    n_actions = env.n_actions

    eval_env_cfg = dict(horizon=args.horizon, substeps=args.substeps, dt=args.dt,
                        w1=args.w1, w2=args.w2, wa1=args.wa1, wa2=args.wa2,
                        g1=args.g1, g2=args.g2, kappa1=args.kappa1, kappa2=args.kappa2,
                        J=args.J, U1=args.U1, U2=args.U2,
                        n_actions1=args.n_actions1, n_actions2=args.n_actions2,
                        randomize=args.randomize_eval)

    d_phi = n_actions
    enc = PhiEncoder(n_actions=n_actions, d_phi=d_phi)

    use_memory = (not args.no_memory)
    if use_memory:
        mem = MemoryKernelMLP(d_phi=d_phi, W=args.W, hidden=args.k_hidden, num_freqs=args.k_freqs).to(device)
        mem_tgt = MemoryKernelMLP(d_phi=d_phi, W=args.W, hidden=args.k_hidden, num_freqs=args.k_freqs).to(device)
        mem_tgt.load_state_dict(mem.state_dict())
    else:
        mem = mem_tgt = None

    pot = PotentialNet(d_phi=d_phi, W=args.W, hidden=args.pot_hidden).to(device)
    pot_tgt = PotentialNet(d_phi=d_phi, W=args.W, hidden=args.pot_hidden).to(device)
    pot_tgt.load_state_dict(pot.state_dict())

    qnet = QNet(d_phi=d_phi, use_memory=use_memory, n_actions=n_actions).to(device)
    qnet_tgt = QNet(d_phi=d_phi, use_memory=use_memory, n_actions=n_actions).to(device)
    qnet_tgt.load_state_dict(qnet.state_dict())

    # Optimizer
    params = [{'params': qnet.parameters(), 'lr': args.lr_q},
              {'params': pot.parameters(),  'lr': args.lr_pot}]
    if use_memory:
        params.append({'params': mem.parameters(), 'lr': args.lr_k, 'weight_decay': args.wd_k})
    opt = Adam(params)

    buf = ReplayBuffer(capacity=args.replay, W=args.W, d_phi=d_phi)

    eps = args.eps_start; eps_decay_steps = max(1, args.eps_decay_steps)
    global_step=0
    returns_env=[]; best_eval_fid = -1.0

    for ep in range(args.episodes):
        obs = env.reset(); enc.reset(); done=False
        phi_deque = deque(maxlen=args.W)

        a_prev=None
        phi_t = enc.encode(obs, a_prev)
        phi_deque.append(np.zeros_like(phi_t))

        ep_env=0.0; nz_used = 0
        ep_cache_hist = []

        while not done:
            hist = list(phi_deque)
            if len(hist)<args.W: hist = [np.zeros_like(phi_t)]*(args.W-len(hist)) + hist
            phi_hist_t = np.stack(hist[-args.W:],0)
            ep_cache_hist.append(np.copy(phi_hist_t))

            with torch.no_grad():
                pt = torch.from_numpy(phi_t).unsqueeze(0).to(device)
                pht = torch.from_numpy(phi_hist_t).unsqueeze(0).to(device)
                pot_scalar = pot_tgt(pht).unsqueeze(-1)
                force_zero = (args.max_pulses is not None and nz_used >= args.max_pulses)
                if force_zero:
                    a = env.zero_action_idx
                else:
                    if use_memory:
                        m = mem(pht)
                        qvals = qnet(pt, pot_scalar, m)
                    else:
                        qvals = qnet(pt, pot_scalar, None)
                    a_greedy = int(qvals.argmax(-1).item())
                    a = random.randrange(n_actions) if random.random()<eps else a_greedy

            obs2, r_env, done, info = env.step(a)
            if info['u1'] != 0.0 or info['u2'] != 0.0: nz_used += 1

            phi_tp1 = enc.encode(obs2, a_prev=a)
            hist_tp1 = list(phi_deque) + [phi_t]
            if len(hist_tp1)<args.W: hist_tp1 = [np.zeros_like(phi_t)]*(args.W-len(hist_tp1)) + hist_tp1
            phi_hist_tp1 = np.stack(hist_tp1[-args.W:],0)

            buf.push(phi_t, phi_hist_t, phi_hist_tp1, a, float(r_env), phi_tp1, bool(done))

            ep_env += r_env
            phi_deque.append(phi_t); phi_t = phi_tp1
            global_step += 1

            if eps > args.eps_end:
                eps -= (args.eps_start - args.eps_end) / eps_decay_steps
                if eps < args.eps_end: eps = args.eps_end

            if len(buf) >= args.batch and global_step % args.train_every == 0:
                phi_t_b, phi_hist_t_b, phi_hist_tp1_b, a_t_b, r_env_b, phi_tp1_b, done_b = buf.sample(args.batch, device)

                with torch.no_grad():
                    phi_tgt_t   = pot_tgt(phi_hist_t_b)      # (B,)
                    phi_tgt_tp1 = pot_tgt(phi_hist_tp1_b)    # (B,)
                    r_shape = args.beta * (args.gamma * phi_tgt_tp1 - phi_tgt_t)  # (B,)

                if use_memory:
                    m_t_b = mem(phi_hist_t_b)
                    q_all = qnet(phi_t_b, phi_tgt_t.unsqueeze(-1), m_t_b)
                else:
                    q_all = qnet(phi_t_b, phi_tgt_t.unsqueeze(-1), None)
                q_a = q_all.gather(1, a_t_b.unsqueeze(1)).squeeze(1)

                with torch.no_grad():
                    if use_memory:
                        m_tp1_online = mem(phi_hist_tp1_b)          # online mem
                        m_tp1_target = mem_tgt(phi_hist_tp1_b)       # target mem
                        q_next_all_online = qnet(phi_tp1_b, phi_tgt_tp1.unsqueeze(-1), m_tp1_online)
                        q_next_all_target = qnet_tgt(phi_tp1_b, phi_tgt_tp1.unsqueeze(-1), m_tp1_target)
                    else:
                        q_next_all_online = qnet(phi_tp1_b, phi_tgt_tp1.unsqueeze(-1), None)
                        q_next_all_target = qnet_tgt(phi_tp1_b, phi_tgt_tp1.unsqueeze(-1), None)
                    if args.double:
                        a_star = q_next_all_online.argmax(1, keepdim=True)
                        q_next = q_next_all_target.gather(1, a_star).squeeze(1)
                    else:
                        q_next = q_next_all_target.max(1).values

                r_total_b = (r_env_b) + r_shape
                y = r_total_b + args.gamma * (1.0 - done_b) * q_next
                loss_q = F.mse_loss(q_a, y)

                opt.zero_grad(); loss_q.backward()
                to_clip = list(qnet.parameters()) + list(pot.parameters())
                if use_memory: to_clip += list(mem.parameters())
                nn.utils.clip_grad_norm_(to_clip, args.grad_clip)
                opt.step()

                polyak_update_(qnet_tgt, qnet, tau=args.tau)
                if use_memory: polyak_update_(mem_tgt, mem, tau=args.tau)

        # MC Potential update
        T = len(ep_cache_hist)
        if T > 0:
            phi_batch = torch.from_numpy(np.stack(ep_cache_hist, 0)).to(device)
            with torch.no_grad():
                t_idx = torch.arange(T, device=device, dtype=torch.float32)
                disc = (args.gamma ** (T - 1 - t_idx))
                y_mc = disc * ep_env
            pred = pot(phi_batch)
            loss_pot_mc = F.mse_loss(pred, y_mc)
            opt.zero_grad(); loss_pot_mc.backward()
            nn.utils.clip_grad_norm_(list(pot.parameters()), args.grad_clip)
            opt.step()
            polyak_update_(pot_tgt, pot, tau=args.tau)

        returns_env.append(ep_env)

        if (ep+1) % args.log_every == 0:
            print(f"[2Q] Ep {ep+1:5d} | env: {ep_env:.3f} | eps: {eps:.3f} | used_pulses: {nz_used}")

        if (ep+1) % args.eval_every == 0:
            succ, fid, avg_nz = evaluate(eval_env_cfg, enc, qnet, mem if use_memory else None,
                                         pot_tgt, args.W, device,
                                         episodes=args.eval_episodes, use_memory=use_memory,
                                         max_pulses=args.max_pulses)
            print(f"[EVAL {ep+1}] success_rate={succ:.2f} | avg_fidelity={fid:.3f} | avg_nonzero_controls={avg_nz:.2f}")
            if fid > best_eval_fid:
                best_eval_fid = fid
                torch.save(qnet.state_dict(), os.path.join(args.outdir, "best_qnet.pt"))
                torch.save(pot.state_dict(), os.path.join(args.outdir, "best_potential.pt"))
                if use_memory:
                    torch.save(mem.state_dict(), os.path.join(args.outdir, "best_mem.pt"))
                print(f"  -> Saved best checkpoint (fid={fid:.3f}) to {args.outdir}")

    # Optional plot
    try:
        import matplotlib.pyplot as plt
        xs = np.arange(1, len(returns_env)+1)
        plt.figure()
        plt.plot(xs, returns_env, label='env (final fidelity)')
        plt.xlabel('Episode'); plt.ylabel('Return'); plt.legend(); plt.tight_layout()
        f1 = os.path.join(args.outdir, 'learning_curve.png'); plt.savefig(f1); print(f"Saved {f1}")
    except Exception as e:
        print("Plotting skipped:", e)

# ============================================================
# ===================== MAML (FOMAML) ========================
# ============================================================
# Stateless functional call (PyTorch 2.x)
from torch.nn.utils.stateless import functional_call

def clone_params(module: nn.Module):
    return {name: p.clone().detach().requires_grad_(True)
            for name,p in module.named_parameters()}

def sgd_inner_update(params, grads, lr):
    return {k: (params[k] - lr * grads[k]) for k in params.keys()}

def functional_forward(module, params, *args, **kwargs):
    return functional_call(module, params, args=args, kwargs=kwargs)


def cat_loss(loss_list):
    if isinstance(loss_list, list) and len(loss_list)>0:
        return torch.stack([l if torch.is_tensor(l) else torch.tensor(l, device=loss_list[0].device)
                            for l in loss_list]).mean()
    elif torch.is_tensor(loss_list):
        return loss_list
    else:
        return torch.tensor(0.0)

class MetaBundle(nn.Module):
    def __init__(self, qnet, mem, pot):
        super().__init__()
        self.qnet = qnet
        self.mem = mem
        self.pot = pot
    def named_param_groups(self):
        groups = [{'params': list(self.qnet.parameters())}]
        if self.mem is not None:
            groups += [{'params': list(self.mem.parameters())}]
        groups += [{'params': list(self.pot.parameters())}]
        return groups
    def clone_param_dicts(self):
        q_params = clone_params(self.qnet)
        m_params = clone_params(self.mem) if self.mem is not None else None
        p_params = clone_params(self.pot)
        return q_params, m_params, p_params

def compute_q_loss_functional(qnet, q_params,
                              mem, m_params,
                              pot_tgt,  # dùng target Φ stateful để ổn định
                              batch, gamma, beta, double, device, use_memory):
    phi_t_b, phi_hist_t_b, phi_hist_tp1_b, a_t_b, r_env_b, phi_tp1_b, done_b = batch

    with torch.no_grad():
        phi_tgt_t   = pot_tgt(phi_hist_t_b)          # (B,)
        phi_tgt_tp1 = pot_tgt(phi_hist_tp1_b)        # (B,)
        r_shape = beta * (gamma * phi_tgt_tp1 - phi_tgt_t)  # (B,)
    pot_scalar_t = phi_tgt_t.unsqueeze(-1)           # (B,1)

    if use_memory and m_params is not None:
        m_t = functional_forward(mem, m_params, phi_hist_t_b)            # (B,d_phi)
        q_all = functional_forward(qnet, q_params, phi_t_b, pot_scalar_t, m_t)
    else:
        q_all = functional_forward(qnet, q_params, phi_t_b, pot_scalar_t, None)

    q_a = q_all.gather(1, a_t_b.unsqueeze(1)).squeeze(1)

    with torch.no_grad():
        if use_memory and m_params is not None:
            m_tp1_online = functional_forward(mem, m_params, phi_hist_tp1_b)
            # FOMAML: tái dùng m_tp1_online cho cả online/target để tránh lệch state
            q_next_all_online = functional_forward(qnet, q_params, phi_tp1_b, phi_tgt_tp1.unsqueeze(-1), m_tp1_online)
            q_next_all_target = q_next_all_online
        else:
            q_next_all_online = functional_forward(qnet, q_params, phi_tp1_b, phi_tgt_tp1.unsqueeze(-1), None)
            q_next_all_target = q_next_all_online

        if double:
            a_star = q_next_all_online.argmax(1, keepdim=True)
            q_next = q_next_all_target.gather(1, a_star).squeeze(1)
        else:
            q_next = q_next_all_target.max(1).values

    r_total_b = (r_env_b) + r_shape
    y = r_total_b + gamma * (1.0 - done_b) * q_next
    loss_q = F.mse_loss(q_a, y)
    return loss_q

def compute_potential_mc_loss_functional(pot, p_params, phi_hist_seq, gamma, final_fid):
    T = phi_hist_seq.size(0)
    with torch.no_grad():
        t_idx = torch.arange(T, device=phi_hist_seq.device, dtype=torch.float32)
        disc = (gamma ** (T - 1 - t_idx))
        y_mc = disc * final_fid
    pred = functional_forward(pot, p_params, phi_hist_seq).squeeze(-1)  # (T,)
    return F.mse_loss(pred, y_mc)

def meta_train(args):
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    ensure_dir(args.outdir)

    # base env just to get shapes
    base_env = QuantumControlEnv2Q(horizon=args.horizon, substeps=args.substeps, dt=args.dt,
                                   w1=args.w1, w2=args.w2, wa1=args.wa1, wa2=args.wa2,
                                   g1=args.g1, g2=args.g2, kappa1=args.kappa1, kappa2=args.kappa2,
                                   J=args.J, U1=args.U1, U2=args.U2,
                                   n_actions1=args.n_actions1, n_actions2=args.n_actions2,
                                   randomize=False)
    n_actions = base_env.n_actions
    d_phi = n_actions
    enc = PhiEncoder(n_actions=n_actions, d_phi=d_phi)
    use_memory = (not args.no_memory)

    mem = MemoryKernelMLP(d_phi=d_phi, W=args.W, hidden=args.k_hidden, num_freqs=args.k_freqs).to(device) if use_memory else None
    pot = PotentialNet(d_phi=d_phi, W=args.W, hidden=args.pot_hidden).to(device)
    qnet = QNet(d_phi=d_phi, use_memory=use_memory, n_actions=n_actions).to(device)

    bundle = MetaBundle(qnet, mem, pot)
    meta_opt = Adam(bundle.named_param_groups(), lr=args.lr_q)

    best_eval_fid = -1.0

    def run_episode_collect(env, q_params, m_params, p_params, eps=0.2, max_pulses=args.max_pulses):
        o = env.reset(); enc.reset(); done=False
        phi_deque = deque(maxlen=args.W)
        a_prev=None
        phi_t = enc.encode(o, a_prev)
        phi_deque.append(np.zeros_like(phi_t))
        ep_env = 0.0
        nz_used = 0
        ep_cache = []
        while not done:
            hist = list(phi_deque)
            if len(hist)<args.W: hist = [np.zeros_like(phi_t)]*(args.W-len(hist)) + hist
            phi_hist_t = np.stack(hist[-args.W:],0)

            with torch.no_grad():
                pt = torch.from_numpy(phi_t).unsqueeze(0).to(device)
                pht = torch.from_numpy(phi_hist_t).unsqueeze(0).to(device)
                pot_scalar = functional_forward(bundle.pot, p_params, pht).unsqueeze(-1)
                force_zero = (max_pulses is not None and nz_used >= max_pulses)
                if force_zero:
                    a = env.zero_action_idx
                else:
                    if use_memory and m_params is not None:
                        m = functional_forward(bundle.mem, m_params, pht)
                        qvals = functional_forward(bundle.qnet, q_params, pt, pot_scalar, m)
                    else:
                        qvals = functional_forward(bundle.qnet, q_params, pt, pot_scalar, None)
                    a_greedy = int(qvals.argmax(-1).item())
                    a = random.randrange(n_actions) if random.random()<eps else a_greedy

            o2, r_env, done, info = env.step(a)
            if info['u1']!=0.0 or info['u2']!=0.0: nz_used += 1

            phi_tp1 = enc.encode(o2, a_prev=a)
            hist_tp1 = list(phi_deque) + [phi_t]
            if len(hist_tp1)<args.W: hist_tp1 = [np.zeros_like(phi_t)]*(args.W-len(hist_tp1)) + hist_tp1
            phi_hist_tp1 = np.stack(hist_tp1[-args.W:],0)

            # store into a small per-task buffer (ep only used for MC Φ)
            ep_cache.append(np.copy(phi_hist_t))
            ep_env += r_env
            phi_deque.append(phi_t); phi_t = phi_tp1

        phi_seq = np.stack(ep_cache,0) if len(ep_cache)>0 else None
        return ep_env, phi_seq

    def maml_inner_step(q_params, m_params, p_params, tbuf, pot_tgt):
        # One inner update using one sampled batch + MC Φ from last episode in tbuf
        # Build a temporary mini-batch from tbuf if possible; else skip Q loss
        if len(tbuf) > 0:
            batch = tbuf.sample(batch_size=min(args.batch, len(tbuf)), device=device)
            loss_q = compute_q_loss_functional(bundle.qnet, q_params,
                                               bundle.mem, m_params,
                                               pot_tgt,
                                               batch=batch, gamma=args.gamma, beta=args.beta,
                                               double=args.double, device=device, use_memory=use_memory)
            grads_q = torch.autograd.grad(loss_q, q_params.values(), retain_graph=False, create_graph=False)
            grads_q = dict(zip(q_params.keys(), grads_q))
            q_params = sgd_inner_update(q_params, grads_q, args.inner_lr_q)

            if use_memory and m_params is not None:
                grads_m = torch.autograd.grad(loss_q, m_params.values(), retain_graph=False, create_graph=False, allow_unused=True)
                grads_m = {k:(g if g is not None else torch.zeros_like(m_params[k])) for (k,g) in zip(m_params.keys(), grads_m)}
                m_params = sgd_inner_update(m_params, grads_m, args.inner_lr_m)
        # Potential MC loss from last episode (if available)
        if tbuf.last_phi_seq is not None:
            phi_seq = torch.from_numpy(tbuf.last_phi_seq).to(device)
            loss_p = compute_potential_mc_loss_functional(bundle.pot, p_params, phi_seq, args.gamma, tbuf.last_final_fid)
            grads_p = torch.autograd.grad(loss_p, p_params.values(), retain_graph=False, create_graph=False)
            grads_p = dict(zip(p_params.keys(), grads_p))
            p_params = sgd_inner_update(p_params, grads_p, args.inner_lr_p)
        return q_params, m_params, p_params

    for ep in range(args.episodes):
        meta_opt.zero_grad()
        meta_losses = []

        for task_id in range(args.meta_tasks):
            # task env randomized
            env_cfg = dict(horizon=args.horizon, substeps=args.substeps, dt=args.dt,
                           w1=args.w1, w2=args.w2, wa1=args.wa1, wa2=args.wa2,
                           g1=args.g1, g2=args.g2, kappa1=args.kappa1, kappa2=args.kappa2,
                           J=args.J, U1=args.U1, U2=args.U2,
                           n_actions1=args.n_actions1, n_actions2=args.n_actions2,
                           randomize=True)

            # clone params for inner loop
            q_params, m_params, p_params = bundle.clone_param_dicts()

            # a tiny per-task buffer
            tbuf = ReplayBuffer(capacity=4096, W=args.W, d_phi=d_phi)

            # support episodes + inner steps
            for _ in range(args.meta_support_episodes):
                env = QuantumControlEnv2Q(**env_cfg)
                ep_env, phi_seq = run_episode_collect(env, q_params, m_params, p_params, eps=0.4)
                tbuf.last_phi_seq = phi_seq
                tbuf.last_final_fid = ep_env
                # approximate Q-batch by reconstructing transitions (optional): skip for simplicity
                # inner updates
                for _ in range(args.meta_inner_steps):
                    # pot_tgt: giữ nguyên bundle.pot để shaping ổn định trong inner
                    q_params, m_params, p_params = maml_inner_step(q_params, m_params, p_params, tbuf, pot_tgt=bundle.pot)

            # query episodes -> meta loss
            q_losses, p_losses = [], []
            q_losses, p_losses = [], []
            for _ in range(args.meta_query_episodes):
                env = QuantumControlEnv2Q(**env_cfg)
                ep_env_q, phi_seq_q = run_episode_collect(env, q_params, m_params, p_params, eps=0.05)
                # giả lập 1 batch Q bằng cách ước lượng từ một step (đơn giản): bỏ qua, hoặc có tbuf_q
                # ở đây ta dùng chỉ MC Φ để ổn định, cộng thêm một batch Q nếu có buffer trước đó
                if phi_seq_q is not None:
                    phi_seq_q = torch.from_numpy(phi_seq_q).to(device)
                    p_losses.append(compute_potential_mc_loss_functional(bundle.pot, p_params, phi_seq_q, args.gamma, ep_env_q))
                # nếu có tbuf support, thêm một batch Q nhỏ
                if len(tbuf) > 0:
                    batch_q = tbuf.sample(batch_size=min(args.batch, len(tbuf)), device=device)
                    q_losses.append(compute_q_loss_functional(bundle.qnet, q_params,
                                                              bundle.mem, m_params,
                                                              pot_tgt=bundle.pot,
                                                              batch=batch_q, gamma=args.gamma, beta=args.beta,
                                                              double=args.double, device=device, use_memory=use_memory))
            meta_loss = cat_loss(q_losses) + cat_loss(p_losses)
            meta_losses.append(meta_loss)

        total_meta_loss = cat_loss(meta_losses)
        total_meta_loss.backward()
        to_clip = list(bundle.qnet.parameters()) + (list(bundle.mem.parameters()) if use_memory else []) + list(bundle.pot.parameters())
        nn.utils.clip_grad_norm_(to_clip, args.grad_clip)
        meta_opt.step()

        if (ep+1) % args.log_every == 0:
            print(f"[META] Ep {ep+1:4d} | meta_loss: {float(total_meta_loss.item()):.4f}")

        if (ep+1) % args.eval_every == 0:
            eval_env_cfg = dict(horizon=args.horizon, substeps=args.substeps, dt=args.dt,
                                w1=args.w1, w2=args.w2, wa1=args.wa1, wa2=args.wa2,
                                g1=args.g1, g2=args.g2, kappa1=args.kappa1, kappa2=args.kappa2,
                                J=args.J, U1=args.U1, U2=args.U2,
                                n_actions1=args.n_actions1, n_actions2=args.n_actions2,
                                randomize=args.randomize_eval)
            succ, fid, avg_nz = evaluate(eval_env_cfg, enc, bundle.qnet, bundle.mem if use_memory else None,
                                         bundle.pot, args.W, device,
                                         episodes=args.eval_episodes, use_memory=use_memory,
                                         max_pulses=args.max_pulses)
            print(f"[EVAL {ep+1}] success_rate={succ:.2f} | avg_fidelity={fid:.3f} | avg_nonzero_controls={avg_nz:.2f}")
            if fid > best_eval_fid:
                best_eval_fid = fid
                torch.save(bundle.qnet.state_dict(), os.path.join(args.outdir, "best_qnet_meta.pt"))
                if use_memory: torch.save(bundle.mem.state_dict(), os.path.join(args.outdir, "best_mem_meta.pt"))
                torch.save(bundle.pot.state_dict(), os.path.join(args.outdir, "best_potential_meta.pt"))
                print(f"  -> Saved best meta checkpoint (fid={fid:.3f}) to {args.outdir}")

# ============================================================
# CLI
# ============================================================
def main():
    p = argparse.ArgumentParser()
    # Env
    p.add_argument('--horizon', type=int, default=40)
    p.add_argument('--substeps', type=int, default=5)
    p.add_argument('--dt', type=float, default=0.25)
    p.add_argument('--w1', type=float, default=1.0)
    p.add_argument('--w2', type=float, default=1.0)
    p.add_argument('--wa1', type=float, default=1.0)
    p.add_argument('--wa2', type=float, default=1.0)
    p.add_argument('--g1', type=float, default=0.25)
    p.add_argument('--g2', type=float, default=0.25)
    p.add_argument('--kappa1', type=float, default=0.15)
    p.add_argument('--kappa2', type=float, default=0.15)
    p.add_argument('--J', type=float, default=0.15)
    p.add_argument('--U1', type=float, default=1.0)
    p.add_argument('--U2', type=float, default=1.0)
    p.add_argument('--n_actions1', type=int, default=5)
    p.add_argument('--n_actions2', type=int, default=5)
    p.add_argument('--randomize_train', action='store_true')
    p.add_argument('--randomize_eval', action='store_true')

    # Train (common)
    p.add_argument('--episodes', type=int, default=1000)
    p.add_argument('--W', type=int, default=24)
    p.add_argument('--replay', type=int, default=100000)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--gamma', type=float, default=0.985)
    p.add_argument('--lr_q', type=float, default=3e-4)
    p.add_argument('--lr_k', type=float, default=1e-4)
    p.add_argument('--wd_k', type=float, default=0.0)
    p.add_argument('--lr_pot', type=float, default=1e-3)
    p.add_argument('--tau', type=float, default=0.01)
    p.add_argument('--train_every', type=int, default=1)
    p.add_argument('--grad_clip', type=float, default=1.0)
    p.add_argument('--eps_start', type=float, default=1.0)
    p.add_argument('--eps_end', type=float, default=0.20)
    p.add_argument('--eps_decay_steps', type=int, default=20000)
    p.add_argument('--log_every', type=int, default=50)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--double', action='store_true')
    p.add_argument('--no_memory', action='store_true')

    # Eval
    p.add_argument('--eval_every', type=int, default=100)
    p.add_argument('--eval_episodes', type=int, default=20)

    # Nets
    p.add_argument('--k_hidden', type=int, default=128)
    p.add_argument('--k_freqs', type=int, default=6)
    p.add_argument('--pot_hidden', type=int, default=128)
    p.add_argument('--beta', type=float, default=0.6)           # shaping weight
    p.add_argument('--max_pulses', type=int, default=8)         # hard budget; None để tắt

    # IO
    p.add_argument('--outdir', type=str, default='runs_potential_mc_budget')

    # Sanity
    p.add_argument('--sanity_open_loop', action='store_true')

    # ===== MAML flags =====
    p.add_argument('--meta', action='store_true')
    p.add_argument('--meta_tasks', type=int, default=4)
    p.add_argument('--meta_inner_steps', type=int, default=1)
    p.add_argument('--meta_support_episodes', type=int, default=3)
    p.add_argument('--meta_query_episodes', type=int, default=3)
    p.add_argument('--inner_lr_q', type=float, default=1e-3)
    p.add_argument('--inner_lr_m', type=float, default=5e-4)
    p.add_argument('--inner_lr_p', type=float, default=5e-4)

    args = p.parse_args()

    if args.sanity_open_loop:
        sanity_open_loop(horizon=args.horizon, substeps=args.substeps, dt=args.dt,
                         w1=args.w1, w2=args.w2, wa1=args.wa1, wa2=args.wa2,
                         g1=args.g1, g2=args.g2, kappa1=args.kappa1, kappa2=args.kappa2, J=args.J)
        return

    if args.meta:
        meta_train(args)
    else:
        train(args)

if __name__ == '__main__':
    main()
