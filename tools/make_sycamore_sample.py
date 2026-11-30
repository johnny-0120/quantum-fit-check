# Google Sycamore hardware bitstrings → samples/quantum/sycamore_rcs_counts.csv (8-qubit marginal, Qiskit counts format)
# Source: Google Quantum AI, "Phase transition in Random Circuit Sampling" (Nature 634, 328 (2024)), Zenodo record 11663206,
#   file n69_m04_patches3.tar.gz → measurements_n69_m04_s270_patches3_pABCDCDAB_num_sq8_221117_phase_match.txt
#   (69 qubits, 4 cycles, 200,000 shots on the Sycamore processor; each line is one shot, character i = qubit i in the QASM qubit list).
# We keep qubits 0–7 of the list: q(1,4) q(1,6) q(2,3) q(2,4) q(2,5) q(2,6) q(2,7) q(3,2).
# Usage: python -I tools/make_sycamore_sample.py <measurements_….txt>
import sys, os, math
from collections import Counter
K = 8
shots = [l.strip() for l in open(sys.argv[1]) if l.strip()]
c = Counter(s[:K][::-1] for s in shots)  # reverse so the rightmost character is our q0 (Qiskit convention)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'samples', 'quantum', 'sycamore_rcs_counts.csv')
with open(out, 'w', newline='\n') as f:
    f.write('bitstring,count\n')
    for b, n in sorted(c.items()): f.write(f'{b},{n}\n')
N = len(shots); H = -sum(n / N * math.log2(n / N) for n in c.values())
print('shots', N, 'distinct', len(c), 'empirical entropy (plug-in, all shots) bits', round(H, 4))
