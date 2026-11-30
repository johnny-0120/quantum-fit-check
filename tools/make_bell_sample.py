# Delft loophole-free Bell test (Hensen et al., Nature 526, 682 (2015)) → samples/quantum/bell_delft.csv
# Source: https://data.4tu.nl/datasets/e8cf2991-3153-48ad-b67d-dfd7d7d97fd3 (data.zip, md5 342f29f8288c46575818acd2acebd535)
# Re-implements the valid-trial filters of the authors' bell_open_data_analysis_example.py (Supplementary Information K).
# Usage: python -I tools/make_bell_sample.py <path to bell_open_data.txt>
import sys, os, numpy as np
src = sys.argv[1]
d = np.loadtxt(src, delimiter=',', usecols=np.arange(1, 17), dtype=np.int64)
c1t, c1c, c2t, c2c = d[:, 2], d[:, 3], d[:, 4], d[:, 5]
a, b = d[:, 6], d[:, 7]
roA, roB, exA, exB, invA, invB = d[:, 10], d[:, 11], d[:, 12], d[:, 13], d[:, 14], d[:, 15]
s0, s1, L, sep = 5426350, 5425700, 55000 - 2550, 250000
def win(t, c, off):
    return ((s0 + off <= t) & (t < s0 + off + L) & (c == 0)) | ((s1 + off <= t) & (t < s1 + off + L) & (c == 1))
ev = win(c1t, c1c, 0) & win(c2t, c2c, sep) & (c1c != c2c)
inv = ((invA == 0) | (invA > 250)) & ((invB == 0) | (invB > 250))
trial = ev & inv & (exA == 0) & (exB == 0)
x = (((roA > 10620) & (roA <= 10620 + 3700)).astype(int))
y = (((roB > 10620) & (roB <= 10620 + 3700)).astype(int))
idx = np.where(trial)[0]
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'samples', 'quantum', 'bell_delft.csv')
with open(out, 'w', newline='\n') as f:
    f.write('a,b,x,y\n')
    for i in idx: f.write(f'{a[i]},{b[i]},{x[i]},{y[i]}\n')
# CHSH as in the paper: x,y in {+1,-1} (+1 = photon detected)
X, Y, A, B = 2 * x[idx] - 1, 2 * y[idx] - 1, a[idx], b[idx]
E = [np.mean(X[(A == i) & (B == j)] * Y[(A == i) & (B == j)]) for i, j in [(0, 0), (0, 1), (1, 0), (1, 1)]]
k = int(np.sum(((-1) ** (A * B) * X * Y + 1) / 2))
print('trials', len(idx), 'k', k, 'E', np.round(E, 3), 'S', round(E[0] + E[1] + E[2] - E[3], 3))
