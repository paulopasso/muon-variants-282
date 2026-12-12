"""Appendix G, Tables tab:gain and tab:alloc (Muon and Moonlight rows).

Measures the functional gain of one Newton-Schulz step per matrix type and the effect of one
feed-forward step relative to one attention step on the output distribution, for the dense and
MoE transformers at initialization and on dense AdamW checkpoints (checkpoints/dense/, not
stored in git). Run: python scripts/geometry_probe_func.py
"""
import sys, re, math, torch, numpy as np, collections
root=str(__import__('pathlib').Path(__file__).resolve().parents[1]); sys.path.insert(0, root)
from muonarch.models import build_dense, build_moe
from muonarch.data import FineWeb, lm_val_batches
from muonarch.train import lm_forward_loss
from muonarch.optim import ns, scale, split_params
fw=FineWeb(f'{root}/data/fineweb')
x,y=next(iter(lm_val_batches(fw, 32*256+64, 32))); x=x.cpu(); y=y.cpu()
CFG={'dense':{'muon':0.02,'moonlight':0.004},'moe':{'muon':0.02,'moonlight':0.008}}
def typ(n):
    m=re.search(r'self_attn\.(\w)_proj',n)
    if m: return m.group(1).upper()
    return re.search(r'(\w+)_proj\.weight',n).group(1)
def probe(model,arch,tag):
    model.eval()
    aux=0.01 if arch=='moe' else None
    # capture inputs to every muon-group linear
    groups=split_params(model,'muon',arch); names={id(p):n for n,p in groups.muon}
    mods={n[:-7]:m for n,m in model.named_modules() for n in [n+'.weight'] if any(n==k for k,_ in groups.muon)}
    cap={}
    hs=[m.register_forward_hook(lambda mod,inp,out,k=k: cap.__setitem__(k,(inp[0].detach().reshape(-1,inp[0].shape[-1]),out.detach().reshape(-1,out.shape[-1])))) for k,m in mods.items()]
    model.zero_grad(); loss,ce,_=lm_forward_loss(model,x,y,aux); loss.backward()
    for h in hs: h.remove()
    with torch.no_grad(): base=torch.log_softmax(model(input_ids=x).logits.float(),-1)
    O={n:ns(p.grad) for n,p in groups.muon}
    # per-matrix alignment and relative output change (per unit eta*s)
    stat=collections.defaultdict(list)
    for n,p in groups.muon:
        X,Y=cap[n[:-7]]; d=X@O[n].T
        m_,n_=p.shape
        rmsx=X.pow(2).sum(-1).mean().sqrt(); rmsd=d.pow(2).sum(-1).mean().sqrt()
        sp=torch.linalg.matrix_norm(O[n],2)
        stat[typ(n)].append(((rmsd/(sp*rmsx)).item(), (rmsd/math.sqrt(m_)/(rmsx/math.sqrt(n_))).item(), (rmsd/Y.pow(2).sum(-1).mean().sqrt()).item(), X.shape[0], sp.item()))
    print(f'--- {tag}: per-matrix, unit step (s=1). align = ||dW x||/(||dW||_2 ||x||) ; gain = per-coordinate RMS(dW x)/RMS(x) ; rel = ||dW x||/||W x|| ; tokens')
    iso={'Q':1,'K':1,'V':1,'O':1}
    for t,v in stat.items():
        a=np.array(v); print(f'   {t:5s} align {a[:,0].mean():.3f}  gain {a[:,1].mean():.3f}  rel {a[:,2].mean():.2f}  tokens/matrix {a[:,3].mean():.0f}  ||O||_2 {a[:,4].mean():.3f}')
    # functional effect of each group's step on the output distribution
    res={}
    for rule,eta in CFG[arch].items():
        for frac in (0.1,):
            out={}
            for gname,sel in (('attn',lambda t:t in 'QKVO'),('ffn',lambda t:t in('gate','up','down')),('Q',lambda t:t=='Q'),('K',lambda t:t=='K'),('V',lambda t:t=='V'),('O',lambda t:t=='O'),('gate',lambda t:t=='gate'),('up',lambda t:t=='up'),('down',lambda t:t=='down')):
                saved=[]
                with torch.no_grad():
                    for n,p in groups.muon:
                        if sel(typ(n)):
                            saved.append((p,p.detach().clone())); p.add_(O[n]*scale(p.shape,'keller' if rule=='muon' else 'moonlight'),alpha=-eta*frac)
                    new=torch.log_softmax(model(input_ids=x).logits.float(),-1)
                    kl=(base.exp()*(base-new)).sum(-1).mean().item()
                    dl=(torch.nn.functional.nll_loss(new.reshape(-1,new.shape[-1]),y.reshape(-1))-ce).item()
                    for p,w in saved: p.copy_(w)
                out[gname]=(math.sqrt(kl),dl)
            res[rule]=out
            print(f'   {rule:9s} eta={eta} (x{frac}): sqrtKL  '+'  '.join(f'{g}:{v[0]:.4f}' for g,v in out.items()))
            print(f'             dLoss   '+'  '.join(f'{g}:{v[1]:+.4f}' for g,v in out.items())+f"   | FFN/attn sqrtKL ratio {out['ffn'][0]/out['attn'][0]:.2f}")
    return res
for seed in (1,2):
    torch.manual_seed(seed); probe(build_dense(),'dense',f'dense init seed {seed}')
    torch.manual_seed(seed); probe(build_moe(),'moe',f'moe init seed {seed}')
for step in (244,976):
    ck=torch.load(f'{root}/checkpoints/dense/f93e18a8d0cb@{step}.pt',map_location='cpu',weights_only=False)
    m=build_dense(); m.load_state_dict(ck['model']); probe(m,'dense',f'dense AdamW(lr 1e-3) checkpoint step {step}')
