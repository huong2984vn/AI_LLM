"""Score cached LLM answers with ACC / weighted F1 / MCC on MAC's folds; compare with MAC (E1) and controls."""
import json, sys, glob, numpy as np
from scipy import stats
from metrics import per_fold, fmt
B = json.load(open('baseline_metrics.json')); base = {r['graph']: r for r in B['rows']}
S = json.load(open('graph_stats.json'))
mac = json.load(open('E1_preds_seed8971.json')) if glob.glob('E1_preds_seed8971.json') else None
res = {}
for f in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else 'answers_*.jsonl')):
    ans = [json.loads(l) for l in open(f)]
    for k in sorted({x['shots'] for x in ans}):
        A = [x for x in ans if x['shots'] == k]; inval = sum(x['pred'] is None for x in A)
        rows = [dict(fold=x['fold'], y=int(x['label'] == '[B]'), p=int(x['pred'] == '[B]'), graph=x['graph']) for x in A]  # invalid -> [A] (majority)
        m = per_fold(rows, 'p'); name = f"{A[0]['model']} {k}-shot"
        n = np.array([S[r['graph']]['nodes'] for r in rows]); p = np.array([r['p'] for r in rows])
        rho = stats.pointbiserialr(p, np.log(n)) if 0 < p.mean() < 1 else None
        agree = np.mean([r['p'] == base[r['graph']][f'copy{k}'] for r in rows]) if k else None
        res[name] = dict(n=len(A), invalid=inval, share_B=m['share_B'], **{kk: m[kk] for kk in ('ACC', 'WF1', 'MCC', 'acc', 'wf1', 'mcc')},
                         size_corr=None if rho is None else float(rho.statistic), agree_copy=agree)
        print(f"{name:28s} n={len(A)} invalid={inval} {fmt(m)} | r(pred,log size)={'' if rho is None else f'{rho.statistic:.2f}'} | agrees with copy: {'' if agree is None else f'{100*agree:.1f}%'}")
        if len(m['acc']) == 10:
            # corrected resampled t-test (Nadeau & Bengio 2003), n_test/n_train = 1/8, as in the paper; naive p in brackets
            refs = [('maj', B['metrics']['maj'])] if k == 0 else [(f'copy{k}', B['metrics'][f'copy{k}'])]
            refs += [('rf', B['metrics']['rf']), ('lr', B['metrics']['lr'])]
            if glob.glob('mac_metrics.json'): refs.append(('mac', dict(json.load(open('mac_metrics.json')), name='MAC (E1)')))
            for ref, R in refs:
                for met in ('acc', 'mcc'):
                    d = np.array(m[met]) - np.array(R[met]); sd = d.std(ddof=1)
                    pc = 2 * stats.t.sf(abs(d.mean() / (sd * np.sqrt(1/10 + 1/8))), 9) if sd > 0 else 1.0
                    pn = 2 * stats.t.sf(abs(d.mean() / (sd / np.sqrt(10))), 9) if sd > 0 else 1.0
                    print(f"    vs {R.get('name', ref):28s} d{met.upper()} {d.mean():+.3f}  p_corr={pc:.3f}  [naive {pn:.3f}]")
json.dump(res, open('llm_metrics.json', 'w'), indent=1, default=float)
# ---- LaTeX rows for Table tab:llmres (paste over the orange rows) ----
print('\n% LaTeX rows for tab:llmres')
for name, r in res.items():
    print(f"{name} & no & ${r['ACC'][0]:.2f}\\pm{r['ACC'][1]:.2f}$ & ${r['WF1'][0]:.2f}\\pm{r['WF1'][1]:.2f}$ & "
          f"${r['MCC'][0]:.3f}\\pm{r['MCC'][1]:.3f}$ & {100*r['share_B']:.1f} \\\\")
