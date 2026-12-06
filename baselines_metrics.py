import json, numpy as np
from metrics import per_fold, fmt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
C = json.load(open('retrieval_controls.json')); S = json.load(open('graph_stats.json'))
import os; D = os.environ.get('PROTEINS_DIR', 'data/PROTEINS') + '/PROTEINS_'
ind = np.loadtxt(D+'graph_indicator.txt', dtype=int)-1; y = np.loadtxt(D+'graph_labels.txt', dtype=int)-1
A = np.loadtxt(D+'A.txt', delimiter=',', dtype=int)-1; nl = np.loadtxt(D+'node_labels.txt', dtype=int); at = np.loadtxt(D+'node_attributes.txt')
G = len(y); n = np.bincount(ind, minlength=G); e = np.bincount(ind[A[:, 0]], minlength=G)/2
lab = np.stack([np.bincount(ind[nl == c], minlength=G) for c in range(3)], 1)
deg = np.bincount(A[:, 0], minlength=len(ind)); md = np.bincount(ind, weights=deg, minlength=G)/n; ma = np.bincount(ind, weights=at, minlength=G)/n
X1 = np.log(n)[:, None]; X2 = np.column_stack([np.log(n), np.log(e+1), lab/n[:, None], lab, md, ma])
folds = list(StratifiedKFold(10, shuffle=True, random_state=8971).split(X1, y))
rows = {r['graph']: r for r in C}
for f, (tr, te) in enumerate(folds):
    lr = LogisticRegression(max_iter=5000).fit(X1[tr], y[tr]); rf = RandomForestClassifier(500, random_state=0, min_samples_leaf=3).fit(X2[tr], y[tr])
    for g, a, b in zip(te, lr.predict(X1[te]), rf.predict(X2[te])): rows[int(g)].update(lr=int(a), rf=int(b), maj=0)
R = list(rows.values()); out = {}
for k, name in [('maj', 'Majority class'), ('lr', 'LogReg, log size'), ('rf', 'Random forest, 11 features'), ('knn5', 'kNN-5 on prompt statistics'),
                ('copy2', 'Retrieval-copy, 2-shot examples'), ('copy4', 'Retrieval-copy, 4-shot examples')]:
    m = per_fold(R, k); out[k] = dict(name=name, **{kk: m[kk] for kk in ('acc', 'wf1', 'mcc', 'ACC', 'WF1', 'MCC', 'share_B')}); print(f'{name:32s} {fmt(m)}')
json.dump(dict(rows=R, metrics=out), open('baseline_metrics.json', 'w'))
