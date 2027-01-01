"""No-copy control versus explicit write-position signals."""
from scripts import modal_neural169 as n
from jaxtyping import Float
from scripts.modal_neural169 import torch,F,modal,random,Path,time,json,digest,u,s,m
NAME='taal-170-position'
app=modal.App(NAME,include_source=False)
DIR=n.DIR.parent/'170_icml'
ROOT=n.ROOT.parent/NAME
def check(c):
    assert c['source']==digest(__file__) and c['worker']==digest(n.__file__)
    assert c['mode']=='fixed' and c['width']==0 and c['strength'] in [0.,.25]
def gen(tok,mode,d,i,dev=False):
    rng=random.Random(170000+d*10000+i+1000*dev)
    def ids(text):return tok.encode(text,add_special_tokens=False).ids
    codes=[]
    while len(codes)<4:
        a=''.join(str(rng.randrange(10)) for _ in range(d))
        if (sum(map(int,a))%5==0)!=dev:continue
        b=a[::-1]
        if a==b or a in codes:continue
        codes.extend([a,b])
    length=384 if dev else rng.choice([256,384,512])
    fill=ids(' The grass is green. The sky is blue.')*70
    out=[]
    for j,v in enumerate(codes):
        x=ids(f'The secret number for amber is {v}.')
        out.append(dict(ix=i*4+j,ctx=x+fill[:length-len(x)],q=ids('What is the secret number for amber? The number is'),gold=v,y=ids(v)+[151645]))
    return out
def work(model,c,p,tok,commit,ck,small=False):
    g,w=n.gen,n.write
    vec: Float[torch.Tensor, "128 D_model"] = F.normalize(
        torch.randn(
            128,
            model.config.hidden_size,
            device=model.device,
            generator=torch.Generator(device=model.device).manual_seed(17001),
        ),
        dim=-1,
    )
    def hook(module,args,x):
        return x+c['strength']*x.detach().norm(dim=-1,keepdim=True)*vec[None,:x.size(1)]
    def write(model,mem,x,chunk):
        h=model.model.embed_tokens.register_forward_hook(hook)
        try:return w(model,mem,x,chunk)
        finally:h.remove()
    n.gen,n.write=gen,write
    try:return n.work(model,c,p,tok,{},commit,ck,small)
    finally:n.gen,n.write=g,w
@app.function(image=n.image,**dict(m.opts,max_containers=2,timeout=1800))
def run(c):
    check(c)
    t=time.monotonic()
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    ck=n.parent.ROOT/'pairs-length'/'step320.pt'
    o=work(u.load_model().eval().requires_grad_(False),c,p,s.old.Tokenizer.from_file('/q3tok.json'),s.base.artifacts.commit,ck)
    o['seconds']=time.monotonic()-t
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
