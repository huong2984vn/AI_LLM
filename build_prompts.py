"""Build LLM prompts for PROTEINS on the authors' 10-fold split (seed 8971).
Design follows Elahi & Taghvaei (2024): a context sentence, a tabular block, a text block,
retrieved few-shot demonstrations (balanced by class) and a constrained binary question.
Leakage control: the dataset is never named and classes are anonymised as [A]/[B]."""
import json, numpy as np, networkx as nx
from sklearn.model_selection import StratifiedKFold
import os; D = os.environ.get('PROTEINS_DIR', 'data/PROTEINS') + '/PROTEINS_'
ind = np.loadtxt(D+'graph_indicator.txt', dtype=int) - 1
y = np.loadtxt(D+'graph_labels.txt', dtype=int); y = y - y.min()          # 0 -> class 1 -> [A], 1 -> class 2 -> [B]
A = np.loadtxt(D+'A.txt', delimiter=',', dtype=int) - 1
nl = np.loadtxt(D+'node_labels.txt', dtype=int); nl = nl - nl.min()
at = np.loadtxt(D+'node_attributes.txt')
N = len(y); starts = np.searchsorted(ind, np.arange(N)); ends = np.append(starts[1:], len(ind))
eg = ind[A[:, 0]]
G = []
for g in range(N):
    H = nx.Graph(); H.add_nodes_from(range(ends[g]-starts[g]))
    e = A[eg == g] - starts[g]; H.add_edges_from([(int(a), int(b)) for a, b in e if a != b]); G.append(H)
def stats(g):
    H = G[g]; n = H.number_of_nodes(); m = H.number_of_edges(); t = nl[starts[g]:ends[g]]
    deg = np.array([d for _, d in H.degree()]); cc = nx.number_connected_components(H)
    big = H.subgraph(max(nx.connected_components(H), key=len))
    return dict(nodes=n, edges=m, density=2*m/(n*(n-1)) if n > 1 else 0.0,
                type0=int((t == 0).sum()), type1=int((t == 1).sum()), type2=int((t == 2).sum()),
                mean_degree=float(deg.mean()), max_degree=int(deg.max()), components=cc,
                clustering=float(nx.average_clustering(H)), diameter_largest=nx.diameter(big) if len(big) > 1 else 0,
                mean_attribute=float(at[starts[g]:ends[g]].mean()))
S = [stats(g) for g in range(N)]
def vec(s):  # retrieval embedding of the tabular block
    n = s['nodes']
    return np.array([np.log(n), np.log(s['edges']+1), s['density'], s['type0']/n, s['type1']/n, s['type2']/n,
                     s['mean_degree'], np.log(s['max_degree']+1), np.log(s['components']), s['clustering'],
                     np.log(s['diameter_largest']+1), s['mean_attribute']/100])
X = np.stack([vec(s) for s in S])
SEQ_MAX, ADJ_MAX = 80, 30
def table(s):
    return (f"Nodes: {s['nodes']}; Edges: {s['edges']}; Density: {s['density']:.3f}; "
            f"Node types (0/1/2): {s['type0']}/{s['type1']}/{s['type2']}; Mean degree: {s['mean_degree']:.2f}; "
            f"Max degree: {s['max_degree']}; Connected components: {s['components']}; "
            f"Average clustering: {s['clustering']:.3f}; Diameter of largest component: {s['diameter_largest']}; "
            f"Mean node attribute: {s['mean_attribute']:.1f}")
def text(g):
    t = nl[starts[g]:ends[g]]; H = G[g]; n = len(t)
    seq = ' '.join(map(str, t[:SEQ_MAX])) + (f' ... (+{n-SEQ_MAX} more)' if n > SEQ_MAX else '')
    adj = '; '.join(f"{v}: {','.join(map(str, sorted(H.neighbors(v))))}" for v in range(min(n, ADJ_MAX)))
    return f"Node-type sequence in file order: {seq}\nNeighbours of the first {min(n, ADJ_MAX)} nodes: {adj}" + (" ..." if n > ADJ_MAX else '')
CONTEXT = ("Each record describes a protein as a graph. Nodes are secondary-structure elements of three types (0, 1, 2); "
           "an edge links two elements that are neighbours in the amino-acid sequence or close in 3-D space. "
           "Records belong to one of two anonymous classes, [A] or [B].")
QUESTION = ("Question: Based on the statistics and structure above, does the query protein belong to class [A] or class [B]? "
            "Answer with exactly one token: [A] or [B].")
LAB = {0: '[A]', 1: '[B]'}
def record(g, with_label):
    r = f"Statistics: {table(S[g])}\n{text(g)}"
    return r + (f"\nClass: {LAB[int(y[g])]}" if with_label else '')
folds = list(StratifiedKFold(10, shuffle=True, random_state=8971).split(np.zeros(N), y))
test_idx = [te for _, te in folds]; val_idx = [test_idx[i-1] for i in range(10)]
out, ctrl = [], []
for f in range(10):
    tr = np.setdiff1d(np.arange(N), np.concatenate([test_idx[f], val_idx[f]]))   # same training split as MAC
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9; Z = (X - mu) / sd
    for q in test_idx[f]:
        d = np.linalg.norm(Z[tr] - Z[q], axis=1)
        near = {c: tr[y[tr] == c][np.argsort(d[y[tr] == c])] for c in (0, 1)}
        dist = {c: np.sort(d[y[tr] == c]) for c in (0, 1)}
        for k in (0, 2, 4):
            per = k // 2
            shots = [(int(near[c][j]), float(dist[c][j])) for c in (0, 1) for j in range(per)]
            shots.sort(key=lambda t: -t[1])          # most similar example placed last, next to the query
            parts = [CONTEXT]
            for i, (s, _) in enumerate(shots, 1): parts.append(f"Example {i}:\n{record(s, True)}")
            parts += [f"Query protein:\n{record(int(q), False)}", QUESTION]
            out.append(dict(id=f"f{f}_g{int(q)}_k{k}", fold=f, graph=int(q), shots=k, label=LAB[int(y[q])],
                            demo_ids=[s for s, _ in shots], prompt='\n\n'.join(parts)))
        knn = tr[np.argsort(d)[:5]]
        ctrl.append(dict(fold=f, graph=int(q), y=int(y[q]), nodes=S[q]['nodes'],
                         copy2=int(dist[1][0] < dist[0][0]),                       # label of the closer balanced example
                         copy4=int(dist[1][:2].mean() < dist[0][:2].mean()),       # class with the closer pair
                         knn5=int(y[knn].mean() > 0.5)))
with open('prompts.jsonl', 'w') as fh:
    for r in out: fh.write(json.dumps(r) + '\n')
json.dump(ctrl, open('retrieval_controls.json', 'w'))
json.dump(S, open('graph_stats.json', 'w'))
L = [len(r['prompt']) for r in out]
for k in (0, 2, 4):
    l = np.array([len(r['prompt']) for r in out if r['shots'] == k]) / 4
    print(f'{k}-shot: {sum(r["shots"]==k for r in out)} prompts, approx tokens mean {l.mean():.0f}, max {l.max():.0f}')
