"""Quantum-native demo data: raw measurement records of quantum states, simulated exactly (numpy), fixed seeds.
Usage: python tools/make_quantum_samples.py → samples/quantum/*.csv
 1. tfim_phase.csv   (classification) one Z-basis shot and one X-basis shot of the ground state of an 8-qubit transverse-field
                     Ising chain H = -Σ Z_i Z_{i+1} - h Σ X_i (open ends); label = phase of the h that produced it
                     (h < 1 ordered / ferromagnetic, h > 1 disordered / paramagnetic). h ~ U(0.2, 1.8) without 0.9 < h < 1.1.
 2. tfim_critical_shots.csv (distribution learning) 600 Z-basis shots of the 10-qubit chain at the critical point h = 1.
 3. iqp_counts.csv   (distribution learning, counts format "bitstring,count" as returned by Qiskit) 1000 shots of a random
                     8-qubit IQP circuit H^n · exp(i Σθ_i Z_i + i Σθ_ij Z_i Z_j) · H^n, the circuit family used in quantum
                     sampling-advantage proposals (Bremner, Montanaro, Shepherd 2016). Same family as the tool's IQP model.
Bit order: q0 is the rightmost character of a bitstring (Qiskit convention); CSV columns are q0, q1, ...
"""
import csv, pathlib, numpy as np
out = pathlib.Path(__file__).resolve().parent.parent / 'samples' / 'quantum'; out.mkdir(parents=True, exist_ok=True)
X = np.array([[0, 1], [1, 0]]); Z = np.diag([1., -1.]); Hd = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
def op(o, i, n):
    m = np.array([[1.]])
    for k in range(n): m = np.kron(o if k == i else np.eye(2), m)   # qubit k ↔ bit k of the basis index (little endian)
    return m
def tfim_ground(n, h):
    H = sum(-op(Z, i, n) @ op(Z, i + 1, n) for i in range(n - 1)) + sum(-h * op(X, i, n) for i in range(n))
    w, V = np.linalg.eigh(H); return V[:, 0]
def to_x_basis(psi, n):
    U = np.array([[1.]])
    for _ in range(n): U = np.kron(Hd, U)
    return U @ psi
def shots(psi, k, rng):
    p = np.abs(psi) ** 2; p /= p.sum(); return rng.choice(len(p), size=k, p=p)
bits = lambda x, n: [(x >> q) & 1 for q in range(n)]
rng = np.random.default_rng(20261130)
# 1
n = 8; rows = []; cache = {}
while len(rows) < 300:
    h = rng.uniform(0.2, 1.8)
    if 0.9 < h < 1.1: continue
    psi = tfim_ground(n, round(h, 3)); z = shots(psi, 1, rng)[0]; x = shots(to_x_basis(psi, n), 1, rng)[0]
    rows.append(bits(z, n) + bits(x, n) + ['有序相（鐵磁）' if h < 1 else '無序相（順磁）'])
with open(out / 'tfim_phase.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow([f'Z量測_q{q}' for q in range(n)] + [f'X量測_q{q}' for q in range(n)] + ['相']); w.writerows(rows)
# 2
n = 10; psi = tfim_ground(n, 1.0)
with open(out / 'tfim_critical_shots.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow([f'q{q}' for q in range(n)]); w.writerows(bits(s, n) for s in shots(psi, 600, rng))
# 3
n = 8; th1 = 0.9 * rng.standard_normal(n); th2 = 0.9 * rng.standard_normal((n, n))
zs = np.array([[1 - 2 * ((x >> q) & 1) for q in range(n)] for x in range(2 ** n)])
phase = zs @ th1 + sum(th2[i, j] * zs[:, i] * zs[:, j] for i in range(n) for j in range(i + 1, n))
psi = to_x_basis(np.exp(1j * phase) / 2 ** (n / 2), n)
c = np.bincount(shots(psi, 1000, rng), minlength=2 ** n)
with open(out / 'iqp_counts.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f); w.writerow(['bitstring', 'count']); w.writerows([format(x, f'0{n}b'), int(k)] for x, k in enumerate(c) if k)
print('written to', out)
p = np.abs(psi) ** 2; p /= p.sum()
print(f'iqp_counts: entropy of the true distribution = {-(p[p > 0] * np.log2(p[p > 0])).sum():.3f} bits (best achievable test bits/sample)')
