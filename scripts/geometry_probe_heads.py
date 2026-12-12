"""Appendix G, Table "Whole-tensor against per-head orthogonalization" (tab:heads).

Compares exact whole-matrix and per-head orthogonalization of the W_Q and W_O gradients of the
dense transformer at initialization and on the AdamW checkpoints under checkpoints/dense/
(written by the budget-curve runs; not stored in git). Run: python scripts/geometry_probe_heads.py
"""
import sys, torch, numpy as np
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from muonarch.models import build_dense
from muonarch.data import FineWeb, lm_val_batches
from muonarch.train import lm_cross_entropy
torch.set_default_dtype(torch.float32)
root=str(__import__('pathlib').Path(__file__).resolve().parents[1])
fw=FineWeb(f'{root}/data/fineweb')
x,y=next(iter(lm_val_batches(fw, 32*256, 32)))
x=x.cpu(); y=y.cpu()
def polar(G):
    U,S,Vh=torch.linalg.svd(G.double(),full_matrices=False); return (U@Vh), S
def probe(model,tag):
    model.zero_grad(); out=model(input_ids=x); loss=lm_cross_entropy(out.logits.float(),y); loss.backward()
    res={'Q':[], 'O':[]}
    for L,layer in enumerate(model.model.layers):
        for name in ('Q','O'):
            G=(layer.self_attn.q_proj if name=='Q' else layer.self_attn.o_proj).weight.grad.double()
            blocks=[G[:64],G[64:]] if name=='Q' else [G[:,:64],G[:,64:]]
            Ow,S=polar(G)
            Oh_blocks=[polar(b)[0] for b in blocks]
            Oh=torch.cat(Oh_blocks,0 if name=='Q' else 1)
            cos=(Ow*Oh).sum()/(Ow.norm()*Oh.norm())
            nuc_w=S.sum(); nuc_h=sum(polar(b)[1].sum() for b in blocks)
            sp_h=torch.linalg.matrix_norm(Oh,2)
            if name=='Q': ov=(Oh_blocks[0]@Oh_blocks[1].T).norm()**2/64
            else: ov=(Oh_blocks[0].T@Oh_blocks[1]).norm()**2/64
            gb=[b.norm().item() for b in blocks]
            # linearized loss decrease per unit spectral-norm budget: <G,O>; headwise scaled to same stacked spectral norm
            res[name].append((cos.item(), (nuc_h/nuc_w).item(), sp_h.item(), ov.item(), max(gb)/min(gb), (S.sum()**2/(S**2).sum()).item(), (nuc_h/sp_h/nuc_w).item()))
    for name,v in res.items():
        a=np.array(v)
        print(f"{tag:22s} {name}: cos(whole,headwise) {a[:,0].mean():.3f} [{a[:,0].min():.3f},{a[:,0].max():.3f}] | <G,O_head>/<G,O_whole> {a[:,1].mean():.3f} | ||O_head||_2 {a[:,2].mean():.3f} (max sqrt2=1.414) | cross-head subspace overlap {a[:,3].mean():.3f} (0=orthogonal, 1=identical) | head grad-norm ratio {a[:,4].mean():.2f} (max {a[:,4].max():.2f}) | same-spectral-budget gain {a[:,6].mean():.3f}")
torch.manual_seed(1); m=build_dense(); probe(m,'init(seed1)')
import glob
for h in ('f93e18a8d0cb',):
    for step in (244,488,976):
        ck=torch.load(f'{root}/checkpoints/dense/{h}@{step}.pt',map_location='cpu',weights_only=False)
        m=build_dense(); m.load_state_dict(ck['model']); probe(m,f'adamw ckpt step {step}')
