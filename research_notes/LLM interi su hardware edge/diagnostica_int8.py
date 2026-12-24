import sys, json, time, math, torch
ROOT, OUT = sys.argv[1], sys.argv[2]
sys.path.insert(0, ROOT)
from validation.load_model import load
from validation import integer_torch as it
from validation.calibration_prompts import CALIBRATION_PROMPTS as CP, PERPLEXITY_TEXT as PT
class NormPT(torch.nn.Module):
    """Project RMSNorm, but with one scale per token instead of one per tensor."""
    def __init__(s, r, nb):
        super().__init__(); s.w=r.weight.detach().double(); s.nb=nb
        s.eps=float(getattr(r,'variance_epsilon',1e-6))
    def forward(s, x):
        q, sc = it.quantize_t(x.double(), s.nb, True); n=x.shape[-1]
        d=((q**2).sum(-1,keepdim=True)+(s.eps*n/(sc*sc)).round().to(torch.int64)).clamp_min(1)
        sd=d.double().sqrt().floor().to(torch.int64).clamp_min(1)
        o=(q*(s.w*it.SCALE).round().to(torch.int64)*math.isqrt(n<<(2*it.B)))//sd
        return (o.double()/(it.SCALE**2)).to(x.dtype)
t0=time.time(); model,tok=load("qwen2.5-0.5b")
orig={n:m for n,m in model.named_modules() if (isinstance(m,torch.nn.Linear) and not n.endswith('lm_head')) or type(m).__name__.endswith('RMSNorm')}
def put(n,m):
    p,_,c=n.rpartition('.'); setattr(model.get_submodule(p),c,m)
def cfg(nb,lin_pt,norm_pt,smooth=False,dp16=(),norm_nb=None):
    for n,m in orig.items():
        if isinstance(m,torch.nn.Linear):
            b=16 if any(n==f'model.layers.{i}.mlp.down_proj' for i in dp16) else nb
            put(n,it.QuantLinear(m,b,lin_pt,smooth,0.5))
        else:
            k=norm_nb or nb; put(n,NormPT(m,k) if norm_pt else it.QuantRMSNorm(m,k))
def text():
    try:
        from huggingface_hub import hf_hub_download; import pandas as pd
        f=hf_hub_download('Salesforce/wikitext','wikitext-2-raw-v1/test-00000-of-00001.parquet',repo_type='dataset')
        return ''.join(pd.read_parquet(f)['text'][:400]),'wikitext2'
    except Exception as e: print('no wikitext',repr(e)[:150]); return None,None
wt,_=text()
W=tok(wt,return_tensors='pt').input_ids[0,:512].view(2,256) if wt else None
P=tok(PT,return_tensors='pt').input_ids; C=tok(CP[0],return_tensors='pt').input_ids
@torch.no_grad()
def ev():
    h=[x[0].double() for x in model(C,output_hidden_states=True).hidden_states]
    f=lambda ids: sum(float(model(i[None],labels=i[None]).loss) for i in ids)/len(ids)
    return h, math.exp(f(P)), (math.exp(f(W)) if W is not None else None)
cos=lambda a,b: float((a*b).sum()/(a.norm()*b.norm()+1e-12))
H,p0,w0=ev()
print('FP ppl',p0,w0,'threads',torch.get_num_threads(),'load',round(time.time()-t0,1))
print('share of residual energy in token 0:',[round(float(h[0].pow(2).sum()/h.pow(2).sum()),4) for h in H])
runs={'int8 naive (project)':(8,0,0),'int8 pt+smooth (project)':(8,1,0,True),'int8 lin per-tensor, norm per-token':(8,0,1),
'int8 per-token everywhere':(8,1,1),'int8 per-token everywhere + smooth':(8,1,1,True),
'int8 per-tensor lin, norm pt, 3 down_proj int16':(8,0,1,False,(2,3,21)),
'int16 naive (project)':(16,0,0),'int16 per-token norm':(16,0,1)}
res={'fp':[p0,w0]}
for k,a in runs.items():
    t=time.time(); cfg(*a); h,p,w=ev()
    ca=[round(cos(x,y),4) for x,y in zip(h,H)]; cr=[round(cos(x[1:],y[1:]),4) for x,y in zip(h,H)]
    res[k]={'ppl_ratio_short':p/p0,'ppl_ratio_wiki512':w and w/w0,'cos_all':ca,'cos_no_tok0':cr}
    print(f"{k}: short x{p/p0:.4g} wiki x{(w/w0) if w else float('nan'):.4g} ({time.time()-t:.0f}s)\n   all {ca[1::3]}\n   -t0 {cr[1::3]}",flush=True)
    json.dump(res,open(OUT,'w'),indent=1)
