"""Write the real demo data sets in samples/real/ from copies bundled with scikit-learn and networkx (no download).
Usage: python tools/make_real_samples.py   (needs scikit-learn, networkx)"""
import csv, pathlib
from sklearn import datasets as D
import networkx as nx
out = pathlib.Path(__file__).resolve().parent.parent / 'samples' / 'real'; out.mkdir(parents=True, exist_ok=True)

def write(name, header, rows):
    with open(out / name, 'w', newline='', encoding='utf-8') as f: w = csv.writer(f); w.writerow(header); w.writerows(rows)

# 1. Iris (Fisher 1936): 150 flowers, 4 measurements in cm, 3 species
b = D.load_iris(); sp = {0: '山鳶尾 setosa', 1: '變色鳶尾 versicolor', 2: '維吉尼亞鳶尾 virginica'}
write('iris.csv', ['花萼長', '花萼寬', '花瓣長', '花瓣寬', '品種'], [[f'{v:g}' for v in x] + [sp[t]] for x, t in zip(b.data, b.target)])
# 2. Breast Cancer Wisconsin (Diagnostic), the 10 "mean" cell-nucleus measurements, 569 tumours
b = D.load_breast_cancer(); zh = ['半徑', '紋理', '周長', '面積', '平滑度', '緊密度', '凹度', '凹點數', '對稱性', '碎形維度']
write('breast_cancer.csv', [f'細胞核{z}' for z in zh] + ['診斷'], [[f'{v:.4g}' for v in x[:10]] + ['惡性' if t == 0 else '良性'] for x, t in zip(b.data, b.target)])
# 3. Wine: 178 Italian wines, 13 chemical measurements, 3 cultivars (wineries)
b = D.load_wine(); zh = ['酒精', '蘋果酸', '灰分', '灰分鹼度', '鎂', '總酚', '類黃酮', '非類黃酮酚', '原花青素', '色澤強度', '色調', 'OD280比值', '脯胺酸']
write('wine.csv', zh + ['產地'], [[f'{v:g}' for v in x] + [f'酒莊{t + 1}'] for x, t in zip(b.data, b.target)])
# 4. Zachary karate club: 34 members, 78 friendships weighted by number of shared activities.
# Balanced split into two factions, minimising the strength of friendships cut. x_i = 1 → faction A.
# cut cost of edge (i,j,w) = w·(x_i + x_j − 2 x_i x_j); constraint: exactly 17 members in faction A.
G = nx.karate_club_graph(); name = lambda i: f'成員{i + 1:02d}' + ('（教練Mr. Hi）' if i == 0 else '（社長John A.）' if i == 33 else '')
lin = {i: 0.0 for i in G}; rows = []
for i, j, d in G.edges(data=True): w = d.get('weight', 1); lin[i] += w; lin[j] += w; rows.append(['pair', name(i), name(j), -2 * w, ''])
rows = [['linear', name(i), '', lin[i], ''] for i in G] + rows + [['choose', '派系A', 17, '', '']] + [['member', '派系A', name(i), '', ''] for i in G]
write('karate_club.csv', ['kind', 'a', 'b', 'value', 'penalty'], rows)
# historical split (Zachary 1977) for comparison in the demo guide
write('karate_club_truth.csv', ['成員', '實際加入'], [[name(i), '教練Mr. Hi 派' if G.nodes[i]['club'] == 'Mr. Hi' else '社長 John A. 派'] for i in G])
print('written to', out)
