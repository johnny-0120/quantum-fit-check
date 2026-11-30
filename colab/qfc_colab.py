# %% [markdown]
# # 量子適用性健檢：Colab 完整版
# 網頁版（瀏覽器）有規模上限；這份筆記本用同樣的比較方法跑更大的資料。
# 1. 執行第一格安裝套件  2. 上傳 CSV  3. 在「設定」格選任務與欄位  4. 全部執行
#
# 量子部分為無雜訊精確模擬（numpy 量子態），並用 Qiskit Statevector 核對 QAOA 公式。綠燈只代表值得再測，不代表量子優勢。
# 輸贏用統計檢定判斷：分類用 Nadeau–Bengio 修正 t 檢定（5 折 × REPEATS 次），分布學習用逐筆配對檢定，最佳化的隨機方法各跑 SEEDS 次。
# 最佳化可讀三種格式：邊清單、QUBO 方陣（QUBO_MATRIX = True）、0/1 問題規格表（kind,a,b,value,penalty；可含「剛好選 k 個」限制）。

# %%
# !pip -q install qiskit pandas scikit-learn
import numpy as np, pandas as pd, time, itertools, math, sys
from scipy.linalg import cho_factor, cho_solve, eigh

# %% [markdown]
# ## 設定

# %%
CSV_PATH = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('-') else 'data.csv'  # Colab：上傳後改成檔名
TASK = sys.argv[2] if len(sys.argv) > 2 else 'cls'   # 'opt'（最佳化）, 'cls'（分類）, 'gen'（分布學習）
LABEL = None          # 分類目標欄名；None = 自動（名為 label/is_bot… 或最後一欄）
SRC, DST, WEIGHT = None, None, None   # 最佳化欄位；None = 前三欄
SEED = 7
SEEDS = 3             # 最佳化：每種隨機方法獨立跑幾次
REPEATS = 3           # 分類：5 折交叉驗證重複幾次；分布學習：做幾次不同的資料切分
QUBO_MATRIX = False   # 最佳化：True = 把方陣當 QUBO（對角線是單一變數成本）；有 kind 欄的規格表會自動辨識
MAX_SV_QUBITS = 20    # QAOA 量子態模擬上限（20 約需 16 MB × 數個陣列）
CLS_QUBITS = 8        # 量子核函數量子位元數
CLS_MAX_N = 800
GEN_MAX_BITS = 14
rng = np.random.default_rng(SEED)
df = pd.read_csv(CSV_PATH)
print(df.shape); df.head()

# %% [markdown]
# ## 最佳化：MaxCut／Ising（最大化 Σ w·[z_i≠z_j]）

# %%
def build_graph(df):
    if SRC is None and DST is None and df.shape[0] == df.shape[1] and df.shape[0] >= 3:
        try:
            M = df.values.astype(float)
            if np.isfinite(M).all():
                n = M.shape[0]
                E = [(i, j, 0.5 * (M[i, j] + M[j, i])) for i in range(n) for j in range(i + 1, n) if M[i, j] + M[j, i] != 0]
                return n, np.array(E, float) if E else np.empty((0, 3), float)
        except (TypeError, ValueError):
            pass
    s, d = SRC or df.columns[0], DST or df.columns[1]
    w = WEIGHT or (df.columns[2] if df.shape[1] >= 3 else None)
    E, names, idx = {}, [], {}
    def gid(x):
        if x not in idx: idx[x] = len(names); names.append(x)
        return idx[x]
    sa, sb = df[s].astype(str), df[d].astype(str)
    ww = pd.to_numeric(df[w], errors='coerce').values if w else np.ones(len(df))
    for a, b, x in zip(sa, sb, ww):
        a, b = a.strip(), b.strip()
        if not a or not b or a == b or not np.isfinite(x) or x == 0: continue
        i, j = gid(a), gid(b)
        k = (min(i, j), max(i, j)); E[k] = E.get(k, 0) + float(x)
    edges = np.array([(i, j, x) for (i, j), x in E.items() if x != 0], float) if E else np.empty((0, 3), float)
    return len(names), edges

def build_qubo(df):
    """0/1 problem → Ising with one reference spin. Spec table rows: kind,a,b,value[,penalty]
       linear: cost of choosing a | pair: cost of choosing a and b | member: variable b in group a | choose: group a picks exactly b"""
    cols = [c.lower().strip() for c in df.columns]; d = df.copy(); d.columns = cols
    names, idx = [], {}
    def vid(s):
        s = str(s).strip()
        if s not in idx: idx[s] = len(names); names.append(s)
        return idx[s]
    lin, pairs, olin, opairs, groups = {}, {}, {}, {}, {}
    def addp(M, i, j, v):
        if i != j: k = (min(i, j), max(i, j)); M[k] = M.get(k, 0) + v
    if 'kind' in cols:
        for _, r in d.iterrows():
            kind = str(r['kind']).strip().lower()
            a = '' if pd.isna(r.get('a')) else str(r.get('a')).strip()
            b = '' if pd.isna(r.get('b')) else str(r.get('b')).strip()
            raw_v = r.get('value') if 'value' in cols else None
            v = float(raw_v) if raw_v is not None and pd.notna(raw_v) and str(raw_v).strip() != '' else 0.0
            if kind in ('linear', 'cost') and a: i = vid(a); lin[i] = lin.get(i, 0) + v; olin[i] = olin.get(i, 0) + v
            elif kind in ('pair', 'conflict') and a and b:
                i, j = vid(a), vid(b)
                if i == j: lin[i] = lin.get(i, 0) + v; olin[i] = olin.get(i, 0) + v
                else: addp(pairs, i, j, v); addp(opairs, i, j, v)
            elif kind == 'member' and a and b: groups.setdefault(a, {'k': 1, 'm': [], 'p': None})['m'].append(vid(b))
            elif kind in ('choose', 'exactly') and a:
                g = groups.setdefault(a, {'k': 1, 'm': [], 'p': None}); g['k'] = int(float(b)) if b != '' else 1
                if 'penalty' in cols and pd.notna(r.get('penalty')) and str(r.get('penalty')).strip() != '': g['p'] = float(r['penalty'])
    else:  # square QUBO matrix
        M = df.values.astype(float); names = [str(c) for c in df.columns]
        if M.shape[0] != M.shape[1]: raise ValueError('QUBO 矩陣必須是方陣（列數 = 欄數）。')
        for i in range(len(names)):
            lin[i] = olin[i] = M[i, i]
            for j in range(i + 1, len(names)):
                if M[i, j] + M[j, i]: pairs[(i, j)] = opairs[(i, j)] = M[i, j] + M[j, i]
    nv = len(names)
    if nv < 2: raise ValueError('規格表至少要有 2 個變數。')
    sens = max(abs(olin.get(i, 0)) + sum(abs(v) for (a, b), v in opairs.items() if i in (a, b)) for i in range(nv))
    c0 = 0.0
    for g in groups.values():
        g['m'] = list(dict.fromkeys(g['m']))
        P = g['p'] if g['p'] is not None else max(1.0, 2 * sens); g['p'] = P; k = g['k']
        for i in g['m']: lin[i] = lin.get(i, 0) + P * (1 - 2 * k)
        for x, y in itertools.combinations(g['m'], 2): addp(pairs, x, y, 2 * P)
        c0 += P * k * k
    h = np.zeros(nv); J = {}; cst = c0          # x = (1 - s)/2
    for i, a in lin.items(): cst += a / 2; h[i] -= a / 2
    for (i, j), b in pairs.items(): cst += b / 4; h[i] -= b / 4; h[j] -= b / 4; J[(i, j)] = J.get((i, j), 0) + b / 4
    E = [(i, j, v) for (i, j), v in J.items() if abs(v) > 1e-12] + [(i, nv, h[i]) for i in range(nv) if abs(h[i]) > 1e-12]
    edges = np.array(E, float) if E else np.empty((0, 3), float)
    meta = {'nv': nv, 'names': names, 'const': cst, 'sumW': float(edges[:, 2].sum()) if len(edges) else 0.0, 'olin': olin, 'opairs': opairs, 'groups': groups}
    return nv + 1, edges, meta

def decode_qubo(meta, z):
    x = (z[:meta['nv']] * z[meta['nv']] < 0).astype(int)
    obj = sum(v for i, v in meta['olin'].items() if x[i]) + sum(v for (i, j), v in meta['opairs'].items() if x[i] and x[j])
    viol = [g for g, d in meta['groups'].items() if sum(x[i] for i in d['m']) != d['k']]
    return obj, viol, [meta['names'][i] for i in range(meta['nv']) if x[i]]

def cut(edges, z): i, j, w =edges[:, 0].astype(int), edges[:, 1].astype(int), edges[:, 2]; return float(np.sum(w * (z[i] != z[j])))

def adj_lists(n, edges):
    A = [[] for _ in range(n)]
    for i, j, w in edges: A[int(i)].append((int(j), w)); A[int(j)].append((int(i), w))
    return A

def local_search(n, A, z):
    imp = True
    while imp:
        imp = False
        for i in range(n):
            d = sum(w * z[i] * z[j] for j, w in A[i])
            if d > 1e-12: z[i] = -z[i]; imp = True
    return z

def tabu(n, A, edges, seconds):
    z = local_search(n, A, rng.choice([-1, 1], n)); gain = np.array([sum(w * z[i] * z[j] for j, w in A[i]) for i in range(n)])
    cur = cut(edges, z); best, bz = cur, z.copy(); tl = np.zeros(n, int); it = 0; t0 = time.time()
    while time.time() - t0 < seconds:
        it += 1
        ok = (tl <= it) | (cur + gain > best + 1e-12)
        g = np.where(ok, gain, -np.inf); i = int(np.argmax(g)) if np.isfinite(g).any() else int(rng.integers(n))
        z[i] = -z[i]; cur += gain[i]; gain[i] = -gain[i]
        for j, w in A[i]: gain[j] += 2 * w * z[i] * z[j]
        tl[i] = it + max(3, n // 10) + int(rng.integers(4))
        if cur > best + 1e-12: best, bz = cur, z.copy()
    return bz

def sa(n, A, edges, sweeps):
    z = rng.choice([-1, 1], n); cur = cut(edges, z); best, bz = cur, z.copy()
    mw = np.mean(np.abs(edges[:, 2])); T = 2 * mw; f = (0.005) ** (1 / sweeps)
    for _ in range(sweeps):
        for i in rng.permutation(n):
            d = sum(w * z[i] * z[j] for j, w in A[i])
            if d >= 0 or rng.random() < math.exp(d / T):
                z[i] = -z[i]; cur += d
                if cur > best + 1e-12: best, bz = cur, z.copy()
        T *= f
    return bz

def exact(n, edges):  # vectorised enumeration, n <= 24
    x = np.arange(2 ** (n - 1), dtype=np.int64); val = np.zeros(len(x))
    for i, j, w in edges: val += w * (((x >> int(i)) & 1) != ((x >> int(j)) & 1))
    k = int(np.argmax(val)); return np.array([1 - 2 * ((k >> q) & 1) for q in range(n)])

# p=1 analytic <Z_u Z_v> for C=Σ J Z Z (Ozaeta et al. 2022), same convention as the web engine
def corr(adj, u, v, g, b):
    Au, Av = adj[u], adj[v]; c2 = 2 * g; Juv = Au.get(v, 0.0)
    pu = pv = P1 = P2 = 1.0
    for w, a in Au.items():
        if w == v: continue
        pu *= math.cos(c2 * a); bb = Av.get(w, 0.0); P1 *= math.cos(c2 * (a + bb)); P2 *= math.cos(c2 * (a - bb))
    for w, bb in Av.items():
        if w == u: continue
        pv *= math.cos(c2 * bb)
        if w not in Au: c = math.cos(c2 * bb); P1 *= c; P2 *= c
    return 0.5 * math.sin(4 * b) * math.sin(c2 * Juv) * (pu + pv) - 0.5 * math.sin(2 * b) ** 2 * (P1 - P2)

from scipy.optimize import minimize
def rqaoa(n, edges, ncut=8):
    sc = np.max(np.abs(edges[:, 2])); adj = [dict() for _ in range(n)]
    for i, j, w in edges: i, j = int(i), int(j); adj[i][j] = adj[i].get(j, 0) + w / sc; adj[j][i] = adj[j].get(i, 0) + w / sc
    active, stack, x0 = set(range(n)), [], None
    while len(active) > ncut:
        el = [(u, v, J) for u in active for v, J in adj[u].items() if u < v]
        if not el: break
        E = lambda p: sum(J * corr(adj, u, v, p[0], p[1]) for u, v, J in el)
        if x0 is None: x0 = min(((g, b) for g in np.linspace(0.2, 3.0, 12) for b in np.linspace(0.15, 1.4, 8)), key=E)
        x0 = minimize(E, x0, method='Nelder-Mead', options={'maxiter': 60}).x
        best = (0, None, None)
        for u in active:
            cand = set(adj[u]) | {w for v in adj[u] for w in adj[v]}
            for v in cand:
                if v <= u: continue
                c = corr(adj, u, v, *x0)
                if abs(c) > abs(best[0]) + 1e-12: best = (c, u, v)
        c, u, v = best
        if u is None: break
        s = 1 if c >= 0 else -1
        if len(adj[u]) > len(adj[v]): u, v = v, u
        for w, J in list(adj[u].items()):
            adj[w].pop(u, None)
            if w == v: continue
            nv = adj[v].get(w, 0) + s * J
            if abs(nv) < 1e-12: adj[v].pop(w, None); adj[w].pop(v, None)
            else: adj[v][w] = nv; adj[w][v] = nv
        adj[u].clear(); active.discard(u); stack.append((u, v, s))
    rest = [v for v in sorted(active) if adj[v]]
    z = np.ones(n, int)
    if 0 < len(rest) <= 20:
        bestE, bz = np.inf, None
        for bits in itertools.product([1, -1], repeat=len(rest)):
            zz = dict(zip(rest, bits)); e = sum(J * zz[a] * zz[w] for a in rest for w, J in adj[a].items() if w in zz and w > a)
            if e < bestE: bestE, bz = e, zz
        for a, s_ in bz.items(): z[a] = s_
    elif len(rest) > 20:
        pos = {v: i for i, v in enumerate(rest)}
        subA = [[(pos[w], J) for w, J in adj[v].items() if w in pos] for v in rest]
        subZ = local_search(len(rest), subA, np.ones(len(rest), int))
        for i, v in enumerate(rest): z[v] = int(subZ[i])
    for u, v, s in reversed(stack): z[u] = s * z[v]
    return z

def z_of(idx, n):
    return np.array([1 - 2 * ((int(idx) >> q) & 1) for q in range(n)], int)

def _warm_state(warm):
    psi = np.ones(1, complex)
    for q in range(len(warm)):
        psi = np.kron(np.array([math.cos(warm[q] / 2), math.sin(warm[q] / 2)]), psi)
    return psi

def _cvar_val(pr, C, order, cvar):
    acc = np.cumsum(pr[order]); m = acc < cvar; tail = pr[order] * m
    k = int(np.searchsorted(acc, cvar, side='left')); extra = max(0.0, cvar - (float(acc[k - 1]) if k > 0 else 0.0))
    return float((tail @ C[order] + extra * C[order][min(k, len(C) - 1)]) / cvar)

def qaoa_sv(n, edges, p=1, cvar=None, warm=None, shots=1024):
    sc = np.max(np.abs(edges[:, 2])); x = np.arange(2 ** n)
    C = np.zeros(2 ** n); K = np.zeros(2 ** n)
    for i, j, w in edges:
        diff = ((x >> int(i)) & 1) != ((x >> int(j)) & 1); C += (w / sc) * np.where(diff, -1, 1); K += w * diff
    order = np.argsort(C)
    def run(par):
        g, b = par[:p], par[p:]
        psi = np.full(2 ** n, 2 ** (-n / 2), complex) if warm is None else _warm_state(warm)
        for l in range(p):
            psi = psi * np.exp(-1j * g[l] * C)
            for q in range(n):
                if warm is None: U = np.array([[math.cos(b[l]), -1j * math.sin(b[l])], [-1j * math.sin(b[l]), math.cos(b[l])]])
                else:
                    th = warm[q]; Ry = lambda t: np.array([[math.cos(t / 2), -math.sin(t / 2)], [math.sin(t / 2), math.cos(t / 2)]])
                    U = Ry(th) @ np.diag([np.exp(1j * b[l]), np.exp(-1j * b[l])]) @ Ry(-th)
                psi = psi.reshape(2 ** (n - q - 1), 2, 2 ** q); psi = np.einsum('ab,ibj->iaj', U, psi).reshape(-1)
        return np.abs(psi) ** 2
    def obj(par):
        pr = run(par)
        return float(pr @ C) if cvar is None else _cvar_val(pr, C, order, cvar)
    grid = [np.r_[[g * (l + 1) / p for l in range(p)], [b * (p - l) / p for l in range(p)]] for g in np.linspace(0.25, 2.9, 10) for b in np.linspace(0.15, 1.4, 8)]
    x0 = min(grid, key=obj); res = minimize(obj, x0, method='Nelder-Mead', options={'maxiter': 80 + 40 * p})
    pr = run(res.x); prob = pr / pr.sum()  # optimisation is deterministic; repeat only the measurement
    vals, best_i = [], None
    for _ in range(SEEDS):
        samp = rng.choice(2 ** n, size=shots, p=prob)
        j = int(samp[np.argmax(K[samp])]); vals.append(float(K[j]))
        if best_i is None or K[j] > K[best_i]: best_i = j
    return vals, z_of(best_i, n), float(pr @ K)

def gw_mixing(n, A, edges, rounds=64):  # Goemans–Williamson SDP via low-rank mixing method + hyperplane rounding
    k = min(12, max(2, math.ceil(math.sqrt(2 * n)))); V = rng.standard_normal((n, k)); V /= np.linalg.norm(V, axis=1, keepdims=True)
    for _ in range(400):
        ch = 0.0
        for i in range(n):
            if not A[i]: continue
            g = sum(w * V[j] for j, w in A[i]); s = np.linalg.norm(g)
            if s > 1e-12: nv = -g / s; ch += np.abs(nv - V[i]).sum(); V[i] = nv
        if ch < 1e-7 * n: break
    best, bz = -np.inf, None
    for _ in range(rounds):
        z = np.where(V @ rng.standard_normal(k) >= 0, 1, -1); z = local_search(n, A, z); v = cut(edges, z)
        if v > best: best, bz = v, z.copy()
    return bz

def sv_arrays(n, edges):
    sc = np.max(np.abs(edges[:, 2])); x = np.arange(2 ** n); C = np.zeros(2 ** n); K = np.zeros(2 ** n)
    for i, j, w in edges:
        diff = ((x >> int(i)) & 1) != ((x >> int(j)) & 1); C += (w / sc) * np.where(diff, -1, 1); K += w * diff
    return C, K

def evolve(n, C, gs, bs):  # |+>^n, then layers of e^{-iγC} e^{-iβΣX}
    psi = np.full(2 ** n, 2 ** (-n / 2), complex)
    for g, b in zip(gs, bs):
        psi = psi * np.exp(-1j * g * C); U = np.array([[math.cos(b), -1j * math.sin(b)], [-1j * math.sin(b), math.cos(b)]])
        for q in range(n): psi = np.einsum('ab,ibj->iaj', U, psi.reshape(2 ** (n - q - 1), 2, 2 ** q)).reshape(-1)
    return np.abs(psi) ** 2

def anneal(n, edges, shots=1024):  # simulated quantum annealing, H(s) = -(1-s)ΣX + sC, linear schedule
    C, K = sv_arrays(n, edges); best = None
    for T in (2, 5, 10, 25):
        Kst = min(120, max(10, 4 * T)); dt = T / Kst; s = (np.arange(Kst) + 0.5) / Kst
        pr = evolve(n, C, dt * s, -dt * (1 - s)); e = pr @ C
        if best is None or e < best[0]: best = (e, pr)
    prob = best[1] / best[1].sum()
    vals, best_i = [], None
    for _ in range(SEEDS):
        samp = rng.choice(2 ** n, size=shots, p=prob)
        j = int(samp[np.argmax(K[samp])]); vals.append(float(K[j]))
        if best_i is None or K[j] > K[best_i]: best_i = j
    return vals, z_of(best_i, n)

def he_probs(n, th, L):  # real-amplitude hardware-efficient circuit: RY layer + L × (CZ chain + RY layer)
    x = np.arange(2 ** n); cz = np.ones(2 ** n)
    for q in range(n - 1): cz *= np.where(((x >> q) & 1) & ((x >> (q + 1)) & 1), -1, 1)
    psi = np.zeros(2 ** n); psi[0] = 1; k = 0
    def ry(psi, q, t):
        c, s = math.cos(t / 2), math.sin(t / 2); p = psi.reshape(2 ** (n - q - 1), 2, 2 ** q); a0, a1 = p[:, 0, :].copy(), p[:, 1, :].copy()
        p[:, 0, :] = c * a0 - s * a1; p[:, 1, :] = s * a0 + c * a1; return p.reshape(-1)
    for q in range(n): psi = ry(psi, q, th[k]); k += 1
    for _ in range(L):
        psi = psi * cz
        for q in range(n): psi = ry(psi, q, th[k]); k += 1
    return psi ** 2

def train_he(n, L, dLdp, steps, lr=0.05):  # Adam + exact parameter-shift gradients
    P = n * (L + 1); th = np.r_[np.full(n, np.pi / 2), np.zeros(P - n)] + 0.1 * rng.standard_normal(P); m = np.zeros(P); v = np.zeros(P)
    for st in range(steps):
        gp = dLdp(he_probs(n, th, L)); g = np.zeros(P)
        for k in range(P):
            e = np.zeros(P); e[k] = np.pi / 2; g[k] = gp @ (he_probs(n, th + e, L) - he_probs(n, th - e, L)) / 2
        m = .9 * m + .1 * g; v = .999 * v + .001 * g * g; th -= lr * (m / (1 - .9 ** (st + 1))) / (np.sqrt(v / (1 - .999 ** (st + 1))) + 1e-8)
    return he_probs(n, th, L), P

def grover_adaptive(K):  # Dürr–Høyer / Gilliam et al. threshold search with exact amplification statistics
    N = len(K); ord_idx = np.argsort(K); srt = K[ord_idx]; yi = int(rng.integers(N)); y = K[yi]; calls = 0; m = 1.0; since = 0; cap = math.sqrt(N)
    while since < 4 * cap + 8:
        M = N - np.searchsorted(srt, y + 1e-9, side='right'); k = int(rng.integers(max(1, int(m)))); calls += k
        ps = math.sin((2 * k + 1) * math.asin(math.sqrt(M / N))) ** 2 if M else 0
        if rng.random() < ps: j = N - M + int(rng.integers(M)); yi = int(ord_idx[j]); y = srt[j]; m = 1; since = 0
        else: since += k + 1; m = min(m * 1.2, cap)
    return float(y), calls, yi

def recommend_opt(n, edges, res, nd=None, is_qubo=False):
    nd = n if nd is None else nd
    A = adj_lists(n, edges); col = {}; bip = not is_qubo
    for s in range(n):
        if not bip: break
        if s in col: continue
        col[s] = 1; st = [s]
        while st and bip:
            u = st.pop()
            for v_, _ in A[u]:
                if v_ not in col: col[v_] = -col[u]; st.append(v_)
                elif col[v_] == col[u]: bip = False
    pos = (edges[:, 2] > 0).all(); cl = res[res.類型 == 'classical']; top = cl[cl.最好答案 >= cl.最好答案.max() - 1e-9].sort_values('秒').iloc[0]
    if bip and pos: return '二分圖兩色著色（廣度優先搜尋）：一步得到保證最佳解。工具：networkx nx.bipartite.color'
    if nd <= 25: return f'精確求解：只有 {nd} 個變數，用 Google OR-Tools CP-SAT 或 Gurobi 可保證最佳（「{top.方法}」{top.秒:.3f} 秒已找到最好答案）。'
    return (f'建議用「{top.方法}」（最快拿到最好答案，{top.秒:.3f} 秒）。其他選擇：禁忌搜尋／模擬退火多起點平行；'
            '要品質保證用 OR-Tools 或 Gurobi 整數規劃設時間上限（看 MIP gap）' + ('；GW 半定規劃保證 ≥ 87.8% 最佳（cvxpy）' if pos else '') + '。')

def analyze_opt(df):
    meta = None
    if 'kind' in [c.lower() for c in df.columns] or QUBO_MATRIX: n, edges, meta = build_qubo(df)
    else: n, edges = build_graph(df)
    if n < 3 or len(edges) == 0: raise ValueError('關係網路至少需要 3 個節點和 1 條關係。')
    A = adj_lists(n, edges); out = []; nd = meta['nv'] if meta else n
    def run(name, kind, fn, reps=SEEDS, denom=None):  # fn returns z (array), list of values, or (vals, best_z)
        vals, zs, t0 = [], [], time.time()
        for _ in range(reps):
            o = fn()
            if isinstance(o, tuple):
                vals += o[0]
                if o[1] is not None: zs.append(o[1])
                break
            if isinstance(o, list): vals += o; break
            vals.append(cut(edges, o)); zs.append(o)
        dt = time.time() - t0
        z = zs[int(np.argmax(vals))] if len(zs) == len(vals) and zs else (zs[0] if zs else None)
        row = {'方法': name, '類型': kind, '最好答案': max(vals), '平均': float(np.mean(vals)), '次數': len(vals), '每次秒數': dt / (denom or max(1, len(zs) or 1))}
        if meta is not None:
            row['成本（越低越好）'] = meta['const'] + meta['sumW'] - 2 * max(vals)
            if z is not None: obj, viol, chosen = decode_qubo(meta, z); row['滿足限制'] = not viol; row['選了'] = '、'.join(chosen[:12])
        out.append(row); return z
    if n <= 24: run('精確窮舉', 'classical', lambda: exact(n, edges), 1)
    greedy = run('貪婪區域搜尋 1 次', 'classical', lambda: local_search(n, A, rng.choice([-1, 1], n)))
    run('區域搜尋 32 起點', 'classical', lambda: max((local_search(n, A, rng.choice([-1, 1], n)) for _ in range(32)), key=lambda q: cut(edges, q)))
    run('模擬退火', 'classical', lambda: sa(n, A, edges, max(200, min(2000, 40000 // n))))
    run('禁忌搜尋', 'classical', lambda: tabu(n, A, edges, min(5, 0.2 + 0.01 * n)))
    run('GW 半定規劃', 'classical', lambda: gw_mixing(n, A, edges))
    run('RQAOA（確定性）', 'quantum', lambda: rqaoa(n, edges), 1)
    if n <= MAX_SV_QUBITS:
        for name, kw in [('QAOA p=1', {}), ('QAOA p=2', {'p': 2}), ('CVaR-QAOA α=0.1', {'cvar': 0.1}),
                         ('Warm-start QAOA', {'warm': [2 * math.asin(math.sqrt(0.25 if s > 0 else 0.75)) for s in greedy]})]:
            run(name, 'quantum', lambda kw=kw: qaoa_sv(n, edges, **kw)[:2], 1)
        run('量子退火（模擬）', 'quantum', lambda: anneal(n, edges), 1)
        K = sv_arrays(n, edges)[1]
        def run_grover():
            runs = [grover_adaptive(K) for _ in range(SEEDS)]
            bi = max(runs, key=lambda r_: r_[0])[2]
            return [r_[0] for r_ in runs], z_of(bi, n)
        run('Grover 適應性搜尋', 'quantum', run_grover, 1, denom=SEEDS)
    if n <= 12:
        C, K = sv_arrays(n, edges)
        def run_vqe():
            vals, best_i = [], None
            for _ in range(SEEDS):
                pr, _ = train_he(n, 2, lambda p: C, 40, 0.08)
                samp = rng.choice(2 ** n, size=1024, p=pr / pr.sum())
                j = int(samp[np.argmax(K[samp])]); vals.append(float(K[j]))
                if best_i is None or K[j] > K[best_i]: best_i = j
            return vals, z_of(best_i, n)
        run('VQE（硬體高效線路）', 'quantum', run_vqe, 1, denom=SEEDS)
    res = pd.DataFrame(out)
    bc, bq = res[res.類型 == 'classical'].最好答案.max(), res[res.類型 == 'quantum'].最好答案.max()
    lv = '紅燈：古典較好' if bq < bc - 1e-9 else ('紅燈：規模小，古典窮舉即保證最佳' if nd <= 20 else ('綠燈：量子找到更好的解，請把古典時間預算加大再比' if bq > bc + 1e-9 else '黃燈：量子追平最強古典（非優勢）'))
    print(f'{nd} 個決策變數、{len(edges)} 條關係、隨機方法各跑 {SEEDS} 次 → {lv}')
    rec = recommend_opt(n, edges, res.rename(columns={'每次秒數': '秒'}), nd=nd, is_qubo=(meta is not None))
    if meta is not None and meta['groups']: rec += ' 有限制條件時，整數規劃（OR-Tools CP-SAT）可直接處理限制，不需要懲罰項。'
    print('建議：' + rec); print('量子方法的時間是模擬時間，不代表量子硬體的速度。'); return res

# Qiskit cross-check of the analytic formula on a tiny random graph
def qiskit_check():
    try:
        from qiskit import QuantumCircuit; from qiskit.quantum_info import Statevector, SparsePauliOp
    except ImportError: print('未安裝 qiskit，略過核對'); return
    n = 5; E = [(0, 1, 1.0), (1, 2, -0.5), (2, 3, 0.8), (3, 4, 1.0), (0, 4, 0.3), (1, 3, 0.6)]; g, b = 0.7, 0.4
    qc = QuantumCircuit(n); qc.h(range(n))
    for i, j, w in E: qc.rzz(2 * g * w, i, j)
    qc.rx(2 * b, range(n)); sv = Statevector(qc)
    adj = [dict() for _ in range(n)]
    for i, j, w in E: adj[i][j] = w; adj[j][i] = w
    err = max(abs(sv.expectation_value(SparsePauliOp.from_sparse_list([('ZZ', [u, v], 1)], n)).real - corr(adj, u, v, g, b)) for u in range(n) for v in range(u + 1, n))
    print('Qiskit 核對 p=1 公式，最大誤差', err)

# %% [markdown]
# ## 分類：量子核函數 vs 古典

# %%
CLS_PROTOCOL = 'cls-v2-nested-2026-11-21'   # same protocol as engine.js
INNER_FOLDS = 3

def _miss(v):
    return v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip() == '' or str(v).strip().lower() in ('na', 'null', 'nan')

def _num(v):
    try: x = float(v); return x if math.isfinite(x) else None
    except (TypeError, ValueError): return None

def prep_cls(df):  # parse rows and labels only; nothing is learned from feature values here
    lab = LABEL or next((c for c in df.columns if c.lower() in ('label', 'class', 'target', 'y', 'is_bot', 'fraud', 'churn')), df.columns[-1])
    d = df[[not _miss(v) for v in df[lab]]]
    if len(d) < 10: raise ValueError(f'有效樣本太少（目前 {len(d)} 筆），5 折交叉驗證至少需要 10 筆資料。')
    y_raw = d[lab].astype(str); classes = sorted(y_raw.unique()); y = y_raw.map({c: i for i, c in enumerate(classes)}).values
    if len(classes) < 2: raise ValueError('預測目標欄只有一種值，無法做分類。')
    cols = [c for c in d.columns if c != lab]; raw = d[cols].astype(object).values
    if len(y) > CLS_MAX_N:  # stratified subsample: labels decide which rows enter the study, no feature statistics
        keep = []
        for c in range(len(classes)):
            arr = rng.permutation(np.where(y == c)[0]); k = min(len(arr), max(5, round(CLS_MAX_N * len(arr) / len(y))))
            keep.append(arr[:k])
        idx = rng.permutation(np.concatenate(keep))[:CLS_MAX_N]; raw, y = raw[idx], y[idx]
    P = {'raw': raw, 'cols': cols, 'y': y, 'classes': classes}
    fit_pre(P, np.arange(len(y)), 1)  # schema check only; fitted values discarded
    return P

def fit_pre(P, tr, q):  # fitted on training rows only; same rules as engine.js fitPre
    feats = []
    for j, name in enumerate(P['cols']):
        vals = [v for v in P['raw'][tr, j] if not _miss(v)]
        if not vals: continue
        nums = [x for x in map(_num, vals) if x is not None]
        if len(nums) / len(vals) > 0.95:
            if all(x == nums[0] for x in nums): continue
            feats.append({'name': name, 'j': j, 'kind': 'num', 'fill': float(np.mean(nums))})
        else:
            sv = [str(v) for v in vals]; cnt = pd.Series(sv).value_counts()
            if not 2 <= len(cnt) <= 10: continue
            levels = sorted(cnt.index, key=lambda l: (-cnt[l], l))[:8]
            feats.append({'name': name, 'j': j, 'kind': 'cat', 'levels': levels})
    if not feats: raise ValueError('找不到可用的特徵欄位（需要數值欄，或種類 10 種以內的文字欄）。')
    pre = {'feats': feats}
    pre['names'] = sum([[f['name']] if f['kind'] == 'num' else [f['name'] + '=' + l for l in f['levels']] for f in feats], [])
    E0 = _encode(pre, P['raw'][tr]); pre['mu'] = E0.mean(0); sd = E0.std(0, ddof=1) if len(tr) > 1 else np.zeros(E0.shape[1]); pre['sd'] = np.where(sd > 0, sd, 1.0)
    X = (E0 - pre['mu']) / pre['sd']; dd = X.shape[1]
    if dd <= q: pre['W'], pre['q'], pre['explained'] = None, dd, 1.0
    else:
        w, V = eigh(X.T @ X / len(X)); o = np.argsort(-w)[:q]
        pre['W'], pre['q'], pre['explained'] = V[:, o].T, q, float(np.clip(w[o], 0, None).sum() / (np.clip(w, 0, None).sum() or 1))
    Z = X if pre['W'] is None else X @ pre['W'].T
    pre['zmu'] = Z.mean(0); zs = Z.std(0, ddof=1) if len(tr) > 1 else np.zeros(Z.shape[1]); pre['zsd'] = np.where(zs > 0, zs, 1.0)
    return pre

def _encode(pre, rows):
    out = []
    for r in rows:
        v = []
        for f in pre['feats']:
            x = r[f['j']]
            if f['kind'] == 'num': z = None if _miss(x) else _num(x); v.append(f['fill'] if z is None else z)
            else: v += [1.0 if (not _miss(x) and str(x) == l) else 0.0 for l in f['levels']]
        out.append(v)
    return np.array(out, float)

def transform_pre(pre, P, idx):
    X = (_encode(pre, P['raw'][idx]) - pre['mu']) / pre['sd']; Z = X if pre['W'] is None else X @ pre['W'].T
    return X, (Z - pre['zmu']) / pre['zsd']

def zz_states(Z, lam):
    q = Z.shape[1]; s = np.arange(2 ** q); zb = 1 - 2 * ((s[:, None] >> np.arange(q)) & 1)
    a = lam * Z; ph = a @ zb.T
    for i in range(q):
        for j in range(i + 1, q): ph += 0.5 * lam * np.outer((np.pi - a[:, i]) * (np.pi - a[:, j]), zb[:, i] * zb[:, j])
    psi = np.exp(1j * ph) / 2 ** (q / 2); H = np.array([[1]])
    for _ in range(q): H = np.kron(H, np.array([[1, 1], [1, -1]]) / math.sqrt(2))
    psi = (psi @ H.T) * np.exp(1j * ph); return psi

def bal_acc(pred, yt):
    return float(np.mean([np.mean(pred[yt == c] == c) for c in np.unique(yt)]))

def krr_pred(K, y, tr, te, alpha):
    Y = -np.ones((len(tr), y.max() + 1)); Y[np.arange(len(tr)), y[tr]] = 1
    A = cho_solve(cho_factor(K[np.ix_(tr, tr)] + alpha * np.eye(len(tr))), Y); return (K[np.ix_(te, tr)] @ A).argmax(1)

def make_folds(y, k=5, gen=None):  # stratified; every model uses the same folds
    gen = gen if gen is not None else rng; folds = [[] for _ in range(k)]; f = 0
    for c in np.unique(y):
        for i in gen.permutation(np.where(y == c)[0]): folds[f % k].append(i); f += 1
    return [np.array(sorted(fd), int) for fd in folds]

def projected_features(psi, q):  # <X>,<Y>,<Z> of every qubit (Huang et al. 2021)
    F = []
    for k in range(q):
        p = psi.reshape(len(psi), 2 ** (q - k - 1), 2, 2 ** k); a0, a1 = p[:, :, 0, :], p[:, :, 1, :]
        F += [2 * np.real(np.conj(a0) * a1).sum((1, 2)), 2 * np.imag(np.conj(a0) * a1).sum((1, 2)), (np.abs(a0) ** 2 - np.abs(a1) ** 2).sum((1, 2))]
    return np.array(F).T

def alignment(K, y, idx):  # centred kernel–target alignment (Cortes et al. 2012), training rows only
    Kt = K[np.ix_(idx, idx)]; Y = (y[idx][:, None] == y[idx][None, :]).astype(float); H = np.eye(len(idx)) - 1 / len(idx)
    Kc, Yc = H @ Kt @ H, H @ Y @ H; denom = np.sqrt((Kc * Kc).sum() * (Yc * Yc).sum())
    return float((Kc * Yc).sum() / denom) if denom > 0 else 0.0

def vqc_fit_predict(psi, y, tr, te, q, gen, L=2, steps=150, batch=32, lr=0.08):  # logits = w·<Z_c> + b, exact parameter shift, Adam
    nc = y.max() + 1
    if nc > q: return np.full(len(te), np.bincount(y[tr], minlength=nc).argmax())
    x = np.arange(2 ** q); cz = np.ones(2 ** q); zc = np.array([1 - 2 * ((x >> c) & 1) for c in range(nc)])
    for a in range(q - 1): cz *= np.where(((x >> a) & 1) & ((x >> (a + 1)) & 1), -1, 1)
    def expz(S, th):
        k = 0
        def ry(S, a, t):
            c, s = math.cos(t / 2), math.sin(t / 2); p = S.reshape(len(S), 2 ** (q - a - 1), 2, 2 ** a); a0, a1 = p[:, :, 0, :].copy(), p[:, :, 1, :].copy()
            p[:, :, 0, :] = c * a0 - s * a1; p[:, :, 1, :] = s * a0 + c * a1; return p.reshape(len(S), -1)
        S = S.copy()
        for a in range(q): S = ry(S, a, th[k]); k += 1
        for _ in range(L):
            S = S * cz
            for a in range(q): S = ry(S, a, th[k]); k += 1
        return (np.abs(S) ** 2) @ zc.T
    P = q * (L + 1); th = 0.3 * gen.standard_normal(P); prm = np.r_[th, np.full(nc, 2.0), np.zeros(nc)]; m = np.zeros_like(prm); v = np.zeros_like(prm)
    for st in range(steps):
        bi = gen.choice(tr, min(batch, len(tr)), replace=False); S = psi[bi]; th, w, b = prm[:P], prm[P:P + nc], prm[P + nc:]
        E = expz(S, th); z = E * w + b; z -= z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
        dz = p.copy(); dz[np.arange(len(bi)), y[bi]] -= 1; g = np.zeros_like(prm); g[P:P + nc] = (dz * E).mean(0); g[P + nc:] = dz.mean(0)
        for k in range(P):
            e = np.zeros(P); e[k] = np.pi / 2; g[k] = ((dz * w) * (expz(S, th + e) - expz(S, th - e)) / 2).sum(1).mean()
        m = .9 * m + .1 * g; v = .999 * v + .001 * g * g; prm = prm - lr * (m / (1 - .9 ** (st + 1))) / (np.sqrt(v / (1 - .999 ** (st + 1))) + 1e-8)
    th, w, b = prm[:P], prm[P:P + nc], prm[P + nc:]; return (expz(psi[te], th) * w + b).argmax(1)

def recommend_cls(res, y):
    simple = ['邏輯回歸', '線性', 'k 近鄰', 'RBF', '隨機森林', '神經網路']
    tools = {'邏輯回歸': 'scikit-learn LogisticRegression', '線性': 'scikit-learn LogisticRegression／LinearSVC', 'k 近鄰': 'scikit-learn KNeighborsClassifier',
             'RBF': 'scikit-learn SVC(kernel="rbf")', '隨機森林': 'scikit-learn RandomForestClassifier；XGBoost、LightGBM', '神經網路': 'scikit-learn MLPClassifier；PyTorch'}
    cl = res[res.類型 == 'classical'].sort_values('平衡準確率', ascending=False); top = cl.iloc[0]
    near = cl[top.平衡準確率 - cl.平衡準確率 <= max(top.標準差 / math.sqrt(5), 0.005)].copy()
    near['r'] = near.模型.map(lambda s: next((i for i, k in enumerate(simple) if s.startswith(k)), 99)); pick = near.sort_values('r').iloc[0]
    key = next((k for k in simple if pick.模型.startswith(k)), '線性'); cnt = np.bincount(y)
    msg = f'建議用「{pick.模型}」（{pick.平衡準確率:.1%}）' + ('，分數和第一名差距在誤差內且更簡單' if pick.模型 != top.模型 else '') + f'。工具：{tools[key]}。'
    if cnt.min() / cnt.max() < 0.3: msg += ' 類別不平衡：訓練設 class_weight="balanced"，評估看各類別召回率。'
    return msg

def corrected_t(d, test_frac=0.2):  # Nadeau & Bengio (2003) corrected resampled t-test, one-sided p-values
    from scipy.stats import t as tdist
    d = np.asarray(d); J = len(d); se = math.sqrt((1 / J + test_frac / (1 - test_frac)) * d.var(ddof=1)) or 1e-12; tv = d.mean() / se
    return tv, tdist.sf(tv, J - 1), tdist.sf(-tv, J - 1)

def _cls_models():
    from sklearn.linear_model import LogisticRegression; from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier; from sklearn.neighbors import KNeighborsClassifier
    al = (0.01, 0.1, 1); S5 = (0.03, 0.1, 0.3, 1, 3)
    D = lambda M: ((M[:, None, :] - M[None, :, :]) ** 2).sum(-1)
    def krr(kfn): return lambda C, c, g: krr_pred(kfn(C, c), C['y'], C['tr'], C['te'], c['alpha'])
    def get(C, key, fn):
        if key not in C['cache']: C['cache'][key] = fn()
        return C['cache'][key]
    rbf = lambda C, w, s: get(C, f'rbf{w}{s}', lambda: np.exp(-s / C[w].shape[1] * get(C, 'D' + w, lambda: D(C[w]))))
    zz = lambda C, l: get(C, f'zz{l}', lambda: (lambda P: (P, np.abs(P.conj() @ P.T) ** 2))(zz_states(C['Z'], l)))
    pj = lambda C, l, s: get(C, f'pj{l}_{s}', lambda: np.exp(-s / (3 * C['q']) * get(C, f'pjD{l}', lambda: D(projected_features(zz(C, l)[0], C['q'])))))
    def sk(make): return lambda C, c, g: make(c, g).fit(C['X'][C['tr']], C['y'][C['tr']]).predict(C['X'][C['te']])
    def vqc(C, c, g):
        best = max((0.05, 0.1, 0.2, 0.4), key=lambda l: alignment(zz(C, l)[1], C['y'], C['tr']))
        return vqc_fit_predict(zz(C, best)[0], C['y'], C['tr'], C['te'], C['q'], g)
    grid = lambda **kw: [dict(zip(kw, v)) for v in itertools.product(*kw.values())] or [{}]
    return [
        ('線性核（全部特徵）', 'classical', grid(alpha=al), krr(lambda C, c: get(C, 'lin', lambda: C['X'] @ C['X'].T + 1))),
        ('RBF 核函數（全部特徵）', 'classical', grid(s=S5, alpha=al), krr(lambda C, c: rbf(C, 'X', c['s']))),
        ('RBF 核函數（同量子位元數的輸入）', 'classical', grid(s=S5, alpha=al), krr(lambda C, c: rbf(C, 'Z', c['s']))),
        ('量子核函數 ZZ', 'quantum', grid(lam=(0.05, 0.1, 0.2, 0.4, 0.8), alpha=al), krr(lambda C, c: zz(C, c['lam'])[1])),
        ('投影量子核函數', 'quantum', grid(lam=(0.1, 0.4), s=(0.3, 1, 3), alpha=al), krr(lambda C, c: pj(C, c['lam'], c['s']))),
        ('變分量子分類器 VQC', 'quantum', [{}], vqc),
        ('邏輯回歸（全部特徵）', 'classical', grid(C=(0.1, 1, 10)), sk(lambda c, g: LogisticRegression(C=c['C'], max_iter=2000))),
        ('k 近鄰（全部特徵）', 'classical', grid(n_neighbors=(3, 5, 9, 15)), sk(lambda c, g: KNeighborsClassifier(**c))),
        ('隨機森林（全部特徵）', 'classical', grid(max_depth=(None, 8)), sk(lambda c, g: RandomForestClassifier(n_estimators=200, random_state=int(g.integers(1 << 30)), **c))),
        ('神經網路（全部特徵）', 'classical', grid(alpha=(1e-4, 1e-2)), sk(lambda c, g: MLPClassifier(hidden_layer_sizes=(32,), max_iter=1000, random_state=int(g.integers(1 << 30)), **c))),
    ]

def _ctx(P, tr, te, q):
    pre = fit_pre(P, tr, q); X, Z = transform_pre(pre, P, np.r_[tr, te])
    return {'X': X, 'Z': Z, 'q': pre['q'], 'explained': pre['explained'], 'y': P['y'][np.r_[tr, te]], 'tr': np.arange(len(tr)), 'te': np.arange(len(tr), len(tr) + len(te)), 'cache': {}}

def analyze_cls(df, splits=None):  # protocol v2: nested CV, selection inside the training folds, one pre-defined test
    P = prep_cls(df); y = P['y']; q = CLS_QUBITS
    outer = splits or [(np.setdiff1d(np.arange(len(y)), te), te) for _ in range(REPEATS) for fs in [make_folds(y)] for te in fs]
    models = _cls_models(); per = [[] for _ in models]; sel = []
    for f, (tr, te) in enumerate(outer):
        inner = make_folds(y[tr], INNER_FOLDS, np.random.default_rng([SEED, 991, f])); im = [np.zeros(len(m[2])) for m in models]
        for k, ite in enumerate(inner):
            C = _ctx(P, np.delete(tr, ite), tr[ite], q)
            for mi, (nm, kind, g, fp) in enumerate(models):
                for ci, c in enumerate(g): im[mi][ci] += bal_acc(fp(C, c, np.random.default_rng([SEED, f, k + 1, mi, ci])), C['y'][C['te']]) / INNER_FOLDS
        best = [int(np.argmax(v)) for v in im]
        side = lambda kind: max((mi for mi, m in enumerate(models) if m[1] == kind), key=lambda mi: im[mi][best[mi]])
        qi, cj = side('quantum'), side('classical'); C = _ctx(P, tr, te, q)
        for mi, (nm, kind, g, fp) in enumerate(models): per[mi].append(bal_acc(fp(C, g[best[mi]], np.random.default_rng([SEED, f, 0, mi, best[mi]])), C['y'][C['te']]))
        sel.append({'fold': f, 'quantum': models[qi][0], 'classical': models[cj][0], 'q': per[qi][-1], 'c': per[cj][-1]})
        print(f'外層第 {f + 1}/{len(outer)} 折：量子 {models[qi][0]} {per[qi][-1]:.3f}，古典 {models[cj][0]} {per[cj][-1]:.3f}')
    res = pd.DataFrame([{'模型': m[0], '類型': m[1], '平衡準確率': float(np.mean(per[mi])), '標準差': float(np.std(per[mi], ddof=1)), 'scores': per[mi]} for mi, m in enumerate(models)])
    d = np.array([s['q'] - s['c'] for s in sel]); frac = float(np.mean([len(te) / len(y) for _, te in outer]))
    tv, pQ, pC = corrected_t(d, frac); se = d.mean() / tv if tv else 0.0
    from scipy.stats import t as tdist
    ci = d.mean() + np.array([-1, 1]) * tdist.ppf(0.975, len(d) - 1) * se; eff = d.mean() / (d.std(ddof=1) or 1)
    print(f'協定 {CLS_PROTOCOL}。主要比較（各折內層選出的量子 vs 古典）：差 {d.mean():+.2%}（95% CI {ci[0]:+.2%} ～ {ci[1]:+.2%}），效應量 {eff:.2f}，t = {tv:.2f}，p(量子較好) = {pQ:.3f}，p(古典較好) = {pC:.3f}')
    print('綠燈：量子顯著較好，請用更多資料再驗證' if pQ < 0.05 and d.mean() >= 0.01 else ('紅燈：古典顯著較準' if pC < 0.05 else '黃燈：差距不顯著，選古典'))
    print('探索性結果：校正資料少，燈號不代表可靠的偵測力。各模型分數只供參考、未做檢定。')
    print(recommend_cls(res, y)); return res.drop(columns='scores')

# %% [markdown]
# ## 分布學習：IQP 量子生成模型 vs 古典

# %%
def fwht(a):
    x = np.array(a, copy=True); N = len(x); h = 1
    while h < N:
        x = x.reshape(-1, 2, h); u, v = x[:, 0, :].copy(), x[:, 1, :].copy()
        x[:, 0, :] = u + v; x[:, 1, :] = u - v; x = x.reshape(N); h <<= 1
    return x / math.sqrt(N)

def expand_measurements(df, max_rows=20000):  # same rules as engine.js expandMeasurements; rightmost character = qubit 0 (Qiskit)
    clean = lambda v: str(v).replace(' ', '').replace('_', '')
    bcol = next((c for c in df.columns if (lambda s: len(s) and s.str.fullmatch(r'[01]+').all() and s.str.len().nunique() == 1 and s.str.len().iloc[0] >= 2)(df[c].astype(str).map(clean))), None)
    if bcol is None: return None
    rest = [c for c in df.columns if c != bcol]
    ccol = next((c for c in rest if df[c].astype(str).str.fullmatch(r'\d+(\.0+)?').all()), None)
    if len(rest) > (1 if ccol is not None else 0): return None
    bs = df[bcol].astype(str).map(clean); cnt = df[ccol].astype(float).astype(int).values if ccol is not None else np.ones(len(df), int)
    if cnt.sum() > max_rows: f = cnt * max_rows / cnt.sum(); cnt = np.floor(f).astype(int); cnt[np.argsort(-(f - cnt))[: max_rows - cnt.sum()]] += 1
    nq = len(bs.iloc[0]); rows = [[int(b[nq - 1 - q]) for q in range(nq)] for b, k in zip(bs, cnt) for _ in range(k)]
    print(f'偵測到量子量測結果：{nq} 個量子位元，展開成 {len(rows)} 筆（最右邊的位元是 q0）')
    return pd.DataFrame(rows, columns=[f'q{q}' for q in range(nq)])

def analyze_gen(df):
    m = expand_measurements(df)
    if m is not None: df = m
    B = []
    for c in df.columns:
        v = df[c]
        if v.nunique() == 2: b = (v == sorted(v.dropna().unique())[1]).astype(int)   # same rule as the web version
        elif v.dtype.kind in 'if': b = (v > v.median()).astype(int)
        else: b = (v == v.mode()[0]).astype(int)
        p = float(b.mean())
        if 0.02 < p < 0.98:
            ent = -(p * math.log2(p) + (1 - p) * math.log2(1 - p))
            if ent > 0.05: B.append((ent, b.values))
    B.sort(key=lambda t: t[0], reverse=True)
    B = np.array([b for _, b in B[:GEN_MAX_BITS]]).T
    if B.ndim != 2 or B.shape[1] < 3: raise ValueError('至少需要 3 個有變化的欄位才能做分布學習。')
    nb = B.shape[1]; N = 2 ** nb
    x = (B * (1 << np.arange(nb))).sum(1)
    nte = max(10, len(x) * 3 // 10)
    if len(x) - nte < 20: raise ValueError('資料太少：至少需要約 30 筆。')
    nll = lambda p, d: float(-np.mean(np.log2(np.maximum(p[d], 1e-12))))
    allx = np.arange(N); bits = (allx[:, None] >> np.arange(nb)) & 1
    terms = [(i,) for i in range(nb)] + list(itertools.combinations(range(nb), 2))
    F = np.array([np.prod(1 - 2 * bits[:, list(t)], 1) for t in terms]).astype(float)
    def models(tr):  # every model is fitted on the training rows only; returns [(name, kind, p over all 2^nb patterns)]
        out = []; inner, val = tr[: int(len(tr) * .8)], tr[int(len(tr) * .8):]
        pi = ((tr[:, None] >> np.arange(nb)) & 1).mean(0) * len(tr) / (len(tr) + 2) + 1 / (len(tr) + 2)
        out.append(('各欄獨立', 'classical', np.prod(np.where(bits, pi, 1 - pi), 1)))
        tb = (tr[:, None] >> np.arange(nb)) & 1
        def J(i, j): c = np.ones((2, 2)); np.add.at(c, (tb[:, i], tb[:, j]), 1); return c / c.sum()
        MI = np.zeros((nb, nb))
        for i, j in itertools.combinations(range(nb), 2):
            P = J(i, j); MI[i, j] = MI[j, i] = np.sum(P * np.log(P / np.outer(P.sum(1), P.sum(0))))
        par, used = {0: None}, {0}
        while len(used) < nb:
            i, j = max(((i, j) for i in used for j in range(nb) if j not in used), key=lambda t: MI[t]); par[j] = i; used.add(j)
        p_cl = np.where(bits[:, 0], pi[0], 1 - pi[0])
        for j, i in par.items():
            if i is None: continue
            P = J(i, j); cond = P / P.sum(1, keepdims=True); p_cl = p_cl * cond[bits[:, i], bits[:, j]]
        out.append(('Chow-Liu 樹', 'classical', p_cl))
        hist = lambda d, a: (np.bincount(d, minlength=N) + a) / (len(d) + a * N)
        a_best = min((0.01, 0.05, 0.2, 0.5, 1, 2), key=lambda a: nll(hist(inner, a), val))   # smoothing chosen without test data
        out.append(('平滑直方圖', 'classical', hist(tr, a_best)))
        def bern_mix(d, K):
            db = (d[:, None] >> np.arange(nb)) & 1; pk = np.full(K, 1 / K); mu = 0.25 + 0.5 * rng.random((K, nb))
            for _ in range(80):
                lg = np.log(pk) + db @ np.log(mu).T + (1 - db) @ np.log(1 - mu).T; R = np.exp(lg - lg.max(1, keepdims=True)); R /= R.sum(1, keepdims=True)
                Nk = R.sum(0); pk = (Nk + 1) / (len(d) + K); mu = (R.T @ db + 1) / (Nk[:, None] + 2)
            return np.exp(np.log(pk) + bits @ np.log(mu).T + (1 - bits) @ np.log(1 - mu).T).sum(1)
        Kb = min((2, 4, 8), key=lambda K: nll(bern_mix(inner, K), val)); out.append(('伯努利混合模型', 'classical', bern_mix(tr, Kb)))
        probs = lambda th: np.abs(fwht(np.exp(1j * (th @ F)) / math.sqrt(N))) ** 2
        def fit_iqp(d, sig):
            cd = np.bincount(d, minlength=N) / len(d)
            th = sig * rng.standard_normal(len(terms)); m = np.zeros_like(th); v2 = np.zeros_like(th)
            best_loss, best_th = np.inf, th.copy()
            for st in range(800):
                vv = np.exp(1j * (th @ F)) / math.sqrt(N); a = fwht(vv); pr = np.abs(a) ** 2
                nz = cd > 0; loss = float(-np.sum(cd[nz] * np.log(np.maximum(pr[nz], 1e-15))))
                if loss < best_loss: best_loss, best_th = loss, th.copy()
                bvec = np.where(nz, cd * a.conj() / np.maximum(pr, 1e-15), 0.0); h = fwht(bvec); g = 2 * (F @ np.imag(vv * h))
                m = .9 * m + .1 * g; v2 = .999 * v2 + .001 * g * g; th -= 0.05 * (m / (1 - .9 ** (st + 1))) / (np.sqrt(v2 / (1 - .999 ** (st + 1))) + 1e-8)
            fin_pr = probs(th); nz = cd > 0
            if float(-np.sum(cd[nz] * np.log(np.maximum(fin_pr[nz], 1e-15)))) < best_loss: best_th = th.copy()
            return best_th
        sig_best = min((0.05, 0.4, 0.8, 1.2), key=lambda s: nll(probs(fit_iqp(inner, s)), val))
        out.append((f'IQP 量子生成模型（{nb} 量子位元）', 'quantum', probs(fit_iqp(tr, sig_best))))
        if nb <= 10:  # hardware-efficient quantum circuit Born machine, exact parameter-shift gradient of the NLL
            c = np.bincount(tr, minlength=N) / len(tr)
            pq, _ = train_he(nb, 3, lambda p: np.where(c > 0, -c / np.maximum(p, 1e-12), 0), 150 if nb <= 8 else 80)
            out.append((f'量子電路生成模型 QCBM（{nb} 量子位元）', 'quantum', pq))
        return out
    per = []   # per split: {name: (kind, per-sample log2 p on test)}
    for rep_ in range(REPEATS):
        idx = rng.permutation(len(x)); te, tr = x[idx[:nte]], x[idx[nte:]]
        per.append({nm: (k, np.log2(np.maximum(p[te], 1e-12))) for nm, k, p in models(tr)})
    names = list(per[0]); col = '測試 bits/筆（越低越好）'
    res = pd.DataFrame([{'模型': nm, '類型': per[0][nm][0], col: float(np.mean([-per[r][nm][1].mean() for r in range(REPEATS)])), '標準差（切分間）': float(np.std([-per[r][nm][1].mean() for r in range(REPEATS)]))} for nm in names])
    c = res[res.類型 == 'classical'].sort_values(col).iloc[0].模型; qm = res[res.類型 == 'quantum'].sort_values(col).iloc[0].模型
    d = [per[r][qm][1] - per[r][c][1] for r in range(REPEATS)]   # bits saved by quantum, paired per test row
    dm = float(np.mean([v.mean() for v in d])); se = float(np.mean([v.std(ddof=1) for v in d])) / math.sqrt(nte)   # SE of one split: conservative, splits overlap
    from scipy.stats import norm; z = dm / (se or 1e-12); pQ, pC = norm.sf(z), norm.sf(-z); nq = (res.類型 == 'quantum').sum()
    print(f'最好的量子：{qm}；最好的古典：{c}；量子每筆少 {dm:.3f} bits，z = {z:.2f}，p(量子較好) = {pQ:.3f}，p(古典較好) = {pC:.3f}（{REPEATS} 次切分）')
    print('綠燈：量子顯著較好，請用更多資料再驗證' if pQ < 0.05 / nq and dm >= 0.02 else ('紅燈：古典顯著較好' if pC < 0.05 else '黃燈：差距不顯著，選古典'))
    tools = {'各欄': '各欄獨立抽樣即可', 'Chow-Liu': '貝氏網路（pgmpy TreeSearch＋BayesianNetwork）', '平滑': '經驗分布（pandas value_counts 加平滑）', '伯努利': '潛在類別模型（StepMix／poLCA）'}
    print('建議：' + next(v for k, v in tools.items() if c.startswith(k)) + '；要大量合成資料可用 SDV（Gaussian Copula、CTGAN）。'); return res

# %% [markdown]
# ## 執行

# %%
qiskit_check()
result = {'opt': analyze_opt, 'cls': analyze_cls, 'gen': analyze_gen}[TASK](df)
result
