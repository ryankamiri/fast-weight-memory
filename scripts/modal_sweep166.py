"""Fixed token budgets, matched factual edits and memory-channel exchanges."""
from contextlib import contextmanager
from scripts import modal_paths166 as p
from jaxtyping import Bool, Int
from scripts.modal_paths166 import DIR,w,s,h,m,u,digest,time,torch,F,modal,Path,json
NAME='taal-166-window-density'
ROOT=w.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=h.image.add_local_file(DIR/'sweep-data.json','/sweep166.json')


def region(n,window,device):
    a: Int[torch.Tensor, "n"] = torch.arange(n,device=device)
    delta=a[:,None]-a[None,:]
    return ((delta>=0)&(delta<window))[None,None]


@contextmanager
def writer_window(window):
    # Applies to passage SDPA only, inside one synchronous GPU call.
    sdpa=F.scaled_dot_product_attention
    stats=[]
    def limited(q,k,v,attn_mask=None,dropout_p=0.,is_causal=False,**kw):
        n=q.size(-2)
        assert k.size(-2)==n and n<=128
        assert attn_mask is None or attn_mask.dtype==torch.bool
        mask=region(n,window,q.device)
        if attn_mask is not None:mask=mask & attn_mask
        stats.append(n)
        return sdpa(q,k,v,attn_mask=mask,dropout_p=dropout_p,is_causal=False,**kw)
    F.scaled_dot_product_attention=limited
    try:
        yield stats
    finally:
        F.scaled_dot_product_attention=sdpa


@torch.no_grad()
def reference(model,r,window,tok,check=False):
    # Absolute RoPE positions continue to advance after we evict the older KV.
    ids=r['ctx']+r['q']
    n=len(ids)
    a=h.tensor(model,[ids])
    mask: Bool[torch.Tensor, "1 1 S S_kv"] | None = region(n,window,a.device) if window else None
    out=model(input_ids=a,attention_mask=mask,use_cache=True,logits_to_keep=1)
    gen=[]
    stop=False
    retained=None
    for j in range(10):
        z=out.logits[0,-1]
        assert z.isfinite().all()
        if check and window:
            b=h.tensor(model,[ids+gen])
            zref=model(input_ids=b,attention_mask=region(n+j,window,b.device),use_cache=False,logits_to_keep=1).logits[0,-1]
            torch.testing.assert_close(zref,z,atol=1.e-4,rtol=1.e-4)
        cache=out.past_key_values
        for layer in cache.layers:
            if window and layer.keys.size(-2)>window:
                layer.keys=layer.keys[:,:,-window:].clone()
                layer.values=layer.values[:,:,-window:].clone()
        if j==0:
            retained=sum(v.numel()*v.element_size() for l in cache.layers for v in (l.keys,l.values))
        v=int(z.argmax())
        if v in (151643,151645):
            stop=True
            break
        gen.append(v)
        if j==9:break
        if window:
            for layer in cache.layers:
                layer.keys=layer.keys[:,:,-(window-1):]
                layer.values=layer.values[:,:,-(window-1):]
        pos=h.tensor(model,[[n+j]])
        out=model(input_ids=h.tensor(model,[[v]]),position_ids=pos,past_key_values=cache,use_cache=True,logits_to_keep=1)
    return dict(s.prior.grade(tok,'niah',r,gen),stop=stop,bytes=retained)


def trace(model,mem,cfg,st,r,tok,pair):
    gen=[]
    stop=False
    q: Int[torch.Tensor, "R S_query"] = h.tensor(model,[r['q']])
    boost=w.bonus(model,mem,cfg,st[0],q)[0]
    for j in range(10):
        base=s.segment(model,mem,h.tensor(model,[r['q']+gen]),st[1])[0,-1]
        z=base+boost[j] if j<8 else base
        assert z.isfinite().all()
        if not j:
            margins=[float(v[pair[0]]-v[pair[1]]) for v in (base,boost[0],z)]
        v=int(z.argmax())
        if v in [151643,151645]:
            stop=True
            break
        gen.append(v)
    return dict(s.prior.grade(tok,'niah',r,gen),stop=stop,margin=margins,bytes=sum(p.measure(st)))


@torch.no_grad()
def group(model,mem,cfg,t,rs,tok,small=False):
    if mem is None:
        full=[reference(model,r,0,tok) for r in rs]
        swa={str(j):{str(win):reference(model,rs[j],win,tok,small) for win in [128,512]} for j in [1,3]}
        return dict(primary=full,swa=swa)
    st=[p.states(model,mem,cfg,t,r) for r in rs]
    pair=[tok.encode(rs[i]['gold']).ids[0] for i in [3,4]]
    assert pair[0]!=pair[1]
    native=[trace(model,mem,cfg,z,r,tok,pair) for z,r in zip(st,rs)]
    masks={}
    for j in (1,3):
        r=rs[j]
        masks[str(j)]={}
        for win in (32,64):
            with writer_window(win) as ns:
                v=p.states(model,mem,cfg,t,r)
            assert len(ns)>len(mem)*len(h.tensor(model,[r['ctx']]).split(128,1))
            masks[str(j)][str(win)]=trace(model,mem,cfg,v,r,tok,pair)
    swaps=[]
    for j in (4,5):
        for left,right in ((3,j),(j,3)):
            assert rs[left]['q']==rs[right]['q']
            new=(st[right][0],st[left][1])
            flip=(st[left][0],st[right][1])
            # Reverse rows reuse the identical two hybrids to avoid duplicate inference.
            if left==3:
                a=trace(model,mem,cfg,new,rs[3],tok,pair)
                b=trace(model,mem,cfg,flip,rs[3],tok,pair)
                # All-donor control uses the independent reference decoder.
                alt=p.evaluate(model,mem,cfg,st[right],rs[left],'niah',tok)
                assert alt['ids']==native[right]['ids'] and alt['stop']==native[right]['stop']
            def grade(v):
                return dict(s.prior.grade(tok,'niah',rs[left],v['ids']),stop=v['stop'],margin=v['margin'])
            swaps.append(dict(recipient=left,donor=right,swap_copy=grade(a if left==3 else b),
                              swap_neural=grade(b if left==3 else a)))
    differences=[]
    for j in (4,5):
        dist=lambda a,b:float((a-b).norm()/a.norm().clamp_min(1e-25))
        differences.append(dict(copy=dist(st[3][0],st[j][0]),layers=[
            [dist(x,y) for x,y in zip(v[0],z[0])] for v,z in zip(st[3][1],st[j][1])]))
    return dict(primary=native,masks=masks,swaps=swaps,state_changes=differences)


def check(c):
    assert c['app']==NAME and c['source']==digest(__file__) and c['helper']==digest(p.__file__)
    assert c['name']=='sweep-'+(str(c['training']['runseed']) if c['training'] else 'full')


@app.function(image=image,**dict(m.opts,timeout=1580,max_containers=4))
def run(c):
    check(c)
    start=time.monotonic()
    src=Path('/sweep166.json')
    assert digest(src)==c['data']
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    model=u.load_model().eval().requires_grad_(False)
    mem,cfg=p.parent(model,c,tok) if c['training'] else (None,None)
    ds=json.loads(src.read_text())
    out=[]
    for i,rs in enumerate(ds):
        out.append(group(model,mem,cfg,c['training'],rs,tok))
        if not i or (i+1)%4==0:
            print(c['name'],i+1,[int(v['hit']) for v in out[-1]['primary']],flush=True)
    obj=dict(contract=c,answers=out,seconds=time.monotonic()-start)
    pth=ROOT/c['name']
    pth.mkdir(parents=True,exist_ok=False)
    (pth/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
