"""Appendix G, Table tab:alloc (AdamW row).

Same measurement as geometry_probe_func.py for AdamW's first step (the sign of the gradient).
Run: python scripts/geometry_probe_adam.py
"""
import sys, re, math, torch
root=str(__import__('pathlib').Path(__file__).resolve().parents[1]); sys.path.insert(0, root)
from muonarch.models import build_dense, build_moe
from muonarch.data import FineWeb, lm_val_batches
from muonarch.train import lm_forward_loss
from muonarch.optim import split_params
fw=FineWeb(f'{root}/data/fineweb')
x,y=next(iter(lm_val_batches(fw, 32*256+64, 32)))
def typ(n):
    m=re.search(r'self_attn\.(\w)_proj',n)
    return m.group(1).upper() if m else re.search(r'(\w+)_proj\.weight',n).group(1)
def probe(model,arch,tag,eta=4e-3*0.1):
    model.eval(); model.zero_grad()
    loss,ce,_=lm_forward_loss(model,x,y,0.01 if arch=='moe' else None); loss.backward()
    mats=split_params(model,'muon',arch).muon
    with torch.no_grad(): base=torch.log_softmax(model(input_ids=x).logits.float(),-1)
    out={}
    for g,sel in (('attn','QKVO'),('ffn',('gate','up','down')),('inproj',('gate','up')),('down',('down',))):
        saved=[]
        with torch.no_grad():
            for n,p in mats:
                if typ(n) in sel: saved.append((p,p.detach().clone())); p.add_(torch.sign(p.grad),alpha=-eta)
            new=torch.log_softmax(model(input_ids=x).logits.float(),-1)
            out[g]=math.sqrt((base.exp()*(base-new)).sum(-1).mean().item())
            for p,w in saved: p.copy_(w)
    print(f"{tag}: AdamW first step (sign), sqrtKL "+' '.join(f'{k}:{v:.4f}' for k,v in out.items())+f" | FFN/attn {out['ffn']/out['attn']:.2f}")
for seed in (1,2):
    torch.manual_seed(seed); probe(build_dense(),'dense',f'dense seed {seed}')
    torch.manual_seed(seed); probe(build_moe(),'moe',f'moe   seed {seed}')
