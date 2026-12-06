# Re-run E1 exactly as run.py/main.py, additionally saving test-fold predictions at the selected epoch.
import sys, os, random, json, numpy as np
sys.path[:0] = ['/home/claude/shim', '/home/claude/mac', '/home/claude']
import torch; torch.set_num_threads(1)
import fastattn, variants, dgl
import train_eval
from dgl.data import LegacyTUDataset
from network import Net
import argparse
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 8971
_last = {}
_orig_test = train_eval.test
@torch.no_grad()
def test(model, loader, device):
    model.eval(); correct = loss = num = 0.; preds = []; labels = []
    for g, y in loader:
        out = model(g.to(device)); y = y.long()
        p = out.argmax(1); correct += p.eq(y).sum().item(); num += y.size(0)
        loss += torch.nn.functional.nll_loss(out, y, reduction='sum').item()
        preds += p.tolist(); labels += y.tolist(); 
        probs = torch.exp(out)[:, 1].tolist(); _last.setdefault('prob', []); 
    _last['preds'], _last['labels'] = preds, labels
    return loss / num, correct / num
train_eval.test = test
state = {'fold': -1, 'min': 1e10}; saved = {}
def logger(info):
    if info['fold'] != state['fold']: state.update(fold=info['fold'], min=1e10)
    if info['val_loss'] < state['min']:
        state['min'] = info['val_loss']
        saved[info['fold']] = dict(epoch=info['epoch'], acc=info['test_acc'], preds=list(_last['preds']), labels=list(_last['labels']))
args = argparse.Namespace(seed=seed, folds=10, lr=0.001, weight_decay=0.0001, batch_size=64, nhid=64, pooling_ratio=0.3, dropout_ratio=0.0,
    gnn1='SAGEConv', gnn2='GraphConv', gnn3='GATConv', conv_channel1=16, conv_channel2=8, dataname='PROTEINS', epochs=300, patience=50, device='cpu')
def setseed(s):
    random.seed(s); os.environ['PYTHONHASHSEED'] = str(s); np.random.seed(s); torch.manual_seed(s)
ds = LegacyTUDataset('PROTEINS', raw_dir='/home/claude/mac/data')
for i in range(len(ds)): ds.graph_lists[i] = dgl.add_self_loop(ds.graph_lists[i])
nf, nc, mx = ds.statistics(); args.num_features, args.num_classes, args.max_num_nodes = int(nf), int(nc), int(mx)
setseed(seed); model = Net(args)
_, te, _ = train_eval.k_fold(ds, 10, seed)
train_eval.cross_validation_with_val_set(ds, model, seed=seed, folds=10, lr=args.lr, weight_decay=args.weight_decay, batch_size=64,
    epochs=300, device='cpu', patience=50, logger=logger)
out = {f: dict(saved[f], test_idx=te[f].tolist()) for f in saved}
json.dump(out, open(f'/home/claude/logs/E1_preds_seed{seed}.json', 'w'))
print('fold accs', [round(out[f]['acc'] * 100, 2) for f in sorted(out)])
