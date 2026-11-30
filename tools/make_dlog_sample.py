# Cryptography demo: the discrete-logarithm concept class of Liu, Arunachalam & Temme (Nature Physics 17, 1013 (2021)).
# Label of x in Z_p^*: 1 if log_g(x) lies in the half-interval [0, (p-1)/2), else 0. Learning this from examples is believed to be
# classically hard for large p (it would break discrete log), while a fault-tolerant quantum computer can (Shor's algorithm inside the kernel).
# Small p here (10-bit), so it is only a toy: generic models on a laptop should be near chance.
# Usage: python -I tools/make_dlog_sample.py → samples/quantum/dlog_crypto.csv
import os, random
p, g = 1019, 2
assert all(pow(g, (p - 1) // q, p) != 1 for q in (2, 509))  # g is a primitive root (p-1 = 2·509)
log = {}; v = 1
for e in range(p - 1): log[v] = e; v = v * g % p
rng = random.Random(20261130); xs = rng.sample(range(1, p), 400)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'samples', 'quantum', 'dlog_crypto.csv')
with open(out, 'w', newline='\n') as f:
    f.write(','.join(f'x{i}' for i in range(9, -1, -1)) + ',label\n')
    for x in xs: f.write(','.join(str((x >> i) & 1) for i in range(9, -1, -1)) + ',' + ('1' if log[x] < (p - 1) // 2 else '0') + '\n')
print('rows', len(xs), 'positives', sum(log[x] < (p - 1) // 2 for x in xs))
