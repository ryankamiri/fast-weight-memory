"""Batch one, synchronized timings on identical token counts and fresh-panel controls."""
from scripts import modal_p0_159 as w
from jaxtyping import Int
from scripts.modal_p0_159 import m,h,s,u,torch,time,Path,json,modal,DIR,ROOT
import gc
NAME='taal-159-cached'
app=modal.App(NAME,include_source=False)
def load(model,c,small):
    if c['path']=='full':return None,None
    mem,opt,recipe=m.init(model,c,small)
    if c['path']=='copy':
        stub=torch.nn.Module()
        stub.cfg=mem[0].cfg
        stub.copy_path=mem[0].copy_path
        mem=torch.nn.ModuleList([stub])
    if c['path']=='neural':del mem[0].copy_path
    return mem,recipe
def nbytes(t):return t.numel()*t.element_size()
@torch.no_grad()
def measure(model,mem,recipe,c,x,q):
    gpu=x.is_cuda
    full=mem is None
    size=0
    if full:inp=torch.cat([x,q],1)
    if gpu:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    if full:cache=None
    else:
        mat,banks=w.state(model,mem,recipe,c,x,q)
        if mat is not None:
            boost=w.bonus(model,mem,recipe,mat,q)
            size+=nbytes(mat)
        if banks is not None:size+=sum(nbytes(t) for weights,_ in banks for t in weights)
        inp=q
    tokens=[]
    for j in range(8):
        if full:
            for block in inp.split(c.get('chunk',1024) if inp.size(1)>c.get('threshold',4096) else inp.size(1),1):
                a=model(input_ids=block,past_key_values=cache,use_cache=True,logits_to_keep=1)
                cache=a.past_key_values
            assert cache.get_seq_length()==x.numel()+q.numel()+j
            z=a.logits[:,-1]
        else:
            z=s.segment(model,mem,inp,banks)[:,-1]
            if mat is not None:z=z+boost[:,j]
        val=int(z.argmax())
        if not j:
            if gpu:torch.cuda.synchronize()
            first=time.perf_counter()
        tokens.append(val)
        new=q.new_tensor([[val]])
        inp=new if full else torch.cat([inp,new],1)
    if gpu:torch.cuda.synchronize()
    end=time.perf_counter()
    if full:
        size=sum(nbytes(t) for l in cache.layers for t in [l.keys,l.values])
        size=size*(q.numel()+x.numel())//(q.numel()+x.numel()+7)
    return dict(length=x.numel()+q.numel(),first=first-start,decode=7/(end-first),state=size,peak=torch.cuda.max_memory_allocated() if gpu else 0,tokens=tokens)
@torch.no_grad()
def run(model,c,data,tok,small=False):
    mem,recipe=load(model,c,small)
    gc.collect()
    gpu=model.device.type=='cuda'
    if gpu:torch.cuda.empty_cache()
    fixed=torch.cuda.memory_allocated() if gpu else 0
    r=data['niah_single_2-2k'][0]
    q: Int[torch.Tensor, "R S_query"] = h.tensor(model,[r['q']])
    samples=[]
    for length in ([220] if small else [1024,2048,4096,8192,16384]):
        x: Int[torch.Tensor, "B T"] = h.tensor(model,[(r['ctx']*100)[:length-q.numel()]])
        for i in range(2 if small else 4):
            row=measure(model,mem,recipe,c,x,q)
            if i:samples.append(row)
        print(c['name'],length,row,flush=True)
    out={}
    if c['path'] in ['full','hybrid']:
        for k,rows in (data if mem is None else w.panel(c,data)).items():
            for r in rows:
                st=None if mem is None else w.state(model,mem,recipe,c,h.tensor(model,[r['ctx']]),h.tensor(model,[r['q']]))
                for mode in (['full'] if mem is None else ['native','copy','banks']):
                    ids,stop=m.generate(model,mem,recipe,r['ctx'],r['q'],mode,st,c['limit'])
                    z=s.prior.grade(tok,k,r,ids)
                    z.update(stop=stop)
                    out.setdefault(mode,{}).setdefault(k,[]).append(z)
            print(c['name'],k,len(rows),flush=True)
    return dict(logs=[],answers=out.pop('native',out.pop('full',{})),ablate=out,profile=samples,fixed=fixed,hardware=torch.cuda.get_device_name() if gpu else 'cpu',torch=str(torch.__version__))
@app.function(image=w.image,**dict(m.opts,timeout=4500))
def profile(c):
    start=time.monotonic()
    assert c['source']==s.base.digest(__file__) and c['worker']==s.base.digest(w.__file__) and c['base']==s.base.digest(h.__file__)
    src=Path('/inputs159.json')
    assert s.base.digest(src)==c['data']
    data=json.loads(src.read_text())['test']
    model=u.load_model().eval().requires_grad_(False)
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    obj=run(model,c,data,tok)
    obj.update(contract=c,seconds=time.monotonic()-start)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
