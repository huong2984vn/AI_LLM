import json, numpy as np
from sklearn.metrics import f1_score, matthews_corrcoef, accuracy_score
def per_fold(rows, key):
    """rows: dicts with fold, y, and prediction under `key` (0/1). Returns per-fold ACC/WF1/MCC (%) and pooled."""
    F = sorted({r['fold'] for r in rows}); acc, wf1, mcc = [], [], []
    for f in F:
        t = np.array([r['y'] for r in rows if r['fold'] == f]); p = np.array([r[key] for r in rows if r['fold'] == f])
        acc.append(accuracy_score(t, p) * 100); wf1.append(f1_score(t, p, average='weighted') * 100); mcc.append(matthews_corrcoef(t, p))
    return dict(acc=acc, wf1=wf1, mcc=mcc, ACC=(np.mean(acc), np.std(acc, ddof=1)), WF1=(np.mean(wf1), np.std(wf1, ddof=1)),
                MCC=(np.mean(mcc), np.std(mcc, ddof=1)), share_B=float(np.mean([r[key] for r in rows])))
def fmt(m): return f"ACC {m['ACC'][0]:.2f}±{m['ACC'][1]:.2f} | WF1 {m['WF1'][0]:.2f}±{m['WF1'][1]:.2f} | MCC {m['MCC'][0]:.3f}±{m['MCC'][1]:.3f} | pred B {100*m['share_B']:.1f}%"
