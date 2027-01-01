"""Frozen write controls, held-out wording and matched prompting."""
from scripts import modal_write_profile252 as z
from jaxtyping import Float
from architectures.taal.qwen import memory_shapes as ms
from scripts.modal_write_profile252 import prior, torch, s, a, modal, m, e, digest, Path, time, json, load
D=z.T.parent/'253_write_controls'
NAME='taal-253-address-allocation-and-prompt-controls'
app=modal.App(NAME,include_source=False)
image=z.image.add_local_file(D/'cases.json','/cases253.json')
def reads(net,bank,b):
    return [net.ask(bank,r['q'],cap=9) for r in b['rows']]
def encode(net,v,arms):
    return e.run(net,net.prefill,v['ctx'],v['sp'],arms)
def profile_test(net, b, p: ms.StrengthProfile, test):
    variants=b['variants']
    results={'original':reads(net,net.prefill(variants[0]['ctx']),b)}
    near=None
    for idx,v in enumerate(variants[1:],1):
        far=test=='B2' and idx in (6,8)
        _,own,_=encode(net,v,{})
        ratios=[p[:,:,:,:n].sum()/sum(own[j,i][2].sum() for i in range(net.N)) for j,(_,n) in enumerate(v['sp'])]
        norms={}
        def build(mode):
            def edit(j, l, row: ms.SpanWrite) -> ms.SpanWrite:
                k: Float[torch.Tensor, "1 H S_value d_m"]
                val: Float[torch.Tensor, "1 H S_value d_m"]
                x: Float[torch.Tensor, "1 H S_value 1"]
                k,val,x=row
                n=x.size(2)
                h: Float[torch.Tensor, "1 H S_value 1"] = p[l,:,:,:n]
                if mode=='layer':
                    y: Float[torch.Tensor, "1 H S_value 1"] = x*(h.sum()/x.sum())
                elif mode=='head':
                    y=x*(h.sum(2,keepdim=True)/x.sum(2,keepdim=True))
                elif mode=='first':
                    y=x.clone()
                    if 14<=l<21 or net.N<3:y[:,:,:1]=h[:,:,:1]
                elif mode in ('mass','down'):
                    scale=ratios[j]
                    y=x*scale if mode=='mass' else h/scale
                else:y=h if mode in ('profile','both') else x
                if mode in ('near','both'):k=near[j,l][0]
                if mode=='wrong':
                    k=near[(j+1)%4,l][0]
                    k=k[:,:,torch.arange(n,device=k.device)%k.size(2)]
                if mode in ('head','layer'):
                    dim=2 if mode=='head' else (0,1,2,3)
                    norms.setdefault('check_'+mode,[]).append((y.sum(dim)-h.sum(dim)).abs().max())
                norms.setdefault(mode,[]).append(((y-x)*val).norm())
                return k,val,y
            return edit
        modes=['profile','mass']
        if test!='B1':modes+=['layer','head']
        if test=='B0':modes+=['down','first']
        if far:modes+=['near','both','wrong','self']
        native,cap,states=encode(net,v,{x:build(x) for x in modes})
        if not far: near=cap
        ans={name:reads(net,st,b) for name,st in dict(native=native,**states).items()}
        if far:assert ans['self']==ans['native']
        stats={k:torch.stack(t).reshape(4,net.N).tolist() for k,t in norms.items()}
        assert all(max(map(max,t))<.001 for k,t in stats.items() if k.startswith('check'))
        results[str(idx)]=dict(answers=ans,norms=stats)
    return results
def prompt_test(net,b,prompts):
    bank=net.prefill(b['variants'][0]['ctx'])
    out={}
    for label,x in prompts.items():
        out[label]=[net.ask(bank,x+r['q'],cap=128 if label in ('plain','example1') else 9) for r in b['rows']]
    assert [net.ask(bank,r['q'],cap=9) for r in b['rows']]==[v[:9] for v in out['plain']]
    return out
def intervention(net, b, p: ms.StrengthProfile, test, prompts):
    if test.startswith('B'):return profile_test(net,b,p,test)
    if test.startswith('C'):return prompt_test(net,b,prompts)
    return followup(net,b,p,test)
# phase two
def followup(net, b, p: ms.StrengthProfile, test):
    if test=='A':
        v=b['variants'][0]
        i,j=b['pair']
        ctx=v['ctx'].copy()
        sp=v['sp']
        u,n=sp[i];w,h=sp[j]
        assert h==n
        ctx[u:u+n],ctx[w:w+n]=ctx[w:w+n],ctx[u:u+n]
        donor,cap,_=encode(net,dict(ctx=ctx,sp=sp),{})
        def swap(mode):
            def change(r, l, row: ms.SpanWrite) -> ms.SpanWrite:
                if mode=='self' or r not in (i,j):return row
                other=cap[i+j-r,l]
                return tuple(t if k in mode else x for k,x,t in zip('kve',row,other))
            return change
        native,_,arms=encode(net,v,{x:swap(x) for x in ['k','ve','kve','self']})
        # 'self' includes e in its spelling, so use an explicit identity instead.
        states=dict(native=native,text=donor,**arms)
        out={k:reads(net,h,b) for k,h in states.items()}
        assert out['self']==out['native']
        scores={}
        for key,st in states.items():
            scores[key]=[]
            for r in b['rows']:
                cache={}
                line=[]
                for cand in b['rows']:
                    prefix=()
                    total=0
                    for t in cand['y'][:-1]:
                        if prefix not in cache:
                            logits: Float[torch.Tensor, "vocab_size"] = (
                                net.read(st, r["q"], list(prefix))[0].float().clone()
                            )
                            logits[net.eos]=-torch.inf
                            cache[prefix]=logits.log_softmax(-1)
                        total+=float(cache[prefix][t])
                        prefix+=t,
                    line.append(total/len(prefix))
                scores[key].append(line)
        return dict(answers=out,content=scores)
    out={}
    for form,v in zip(['original','poss'],b['variants']):
        sham=[[o+24,n] for o,n in v['sp']]
        assert all(o//512==(o+n-1)//512 for o,n in sham)
        v=dict(v,sp=v['sp']+sham)
        _,own,_=encode(net,v,{})
        norms={}
        def edit(t,dummy):
            def change(r, l, row: ms.SpanWrite) -> ms.SpanWrite:
                k: Float[torch.Tensor, "1 H S_value d_m"]
                val: Float[torch.Tensor, "1 H S_value d_m"]
                x: Float[torch.Tensor, "1 H S_value 1"]
                k,val,x=row
                if r!=t+4*dummy:return row
                if dummy:
                    tv: Float[torch.Tensor, "1 H S_value d_m"]
                    tx: Float[torch.Tensor, "1 H S_value 1"]
                    _,tv,tx=own[t,l]
                    norm: Float[torch.Tensor, ""] = ((p[l,:,:,:tx.size(2)]-tx)*tv).norm()
                    y: Float[torch.Tensor, "1 H S_value 1"] = x+norm/val.norm().clamp_min(1e-10)
                else:y=p[l,:,:,:x.size(2)]
                norms.setdefault(str((t,dummy)),[]).append(((y-x)*val).norm())
                return k,val,y
            return change
        arms={f'{tag}{i}':edit(i,d) for i in range(4) for d,tag in enumerate(['target','sham'])}
        arms['all']=lambda r,l,row: (row[0],row[1],p[l,:,:,:row[2].size(2)]) if r<4 else row
        native,_,states=encode(net,v,arms)
        ans={k:reads(net,st,b) for k,st in dict(native=native,**states).items()}
        dif=max(float((torch.stack(norms[str((i,0))])-torch.stack(norms[str((i,1))])).abs().max()) for i in range(4))
        assert dif<.01
        out[form]=dict(answers=ans,sham_error=dif)
    return out

def sources():
    return {**z.sources(), '253':digest(__file__)}
@app.function(image=image,**dict(m.opts,gpu='A100-40GB',timeout=1250,max_containers=9,retries=0))
def run(c):
    begin=time.monotonic()
    assert sources()==c['sources'] and digest('/cases253.json')==c['cases'] and digest('/profile252.json')==c['profile']
    ds=load('/cases253.json')
    base=c['base'];prior.check(base)
    s.base.artifacts.reload()
    net,checks=prior.protected(a.b.load(base['baseline']['contract']['recipe']),base)
    p: ms.StrengthProfile = torch.tensor(
        load("/profile252.json")["strength"], device="cuda"
    )
    assert all(digest(q)==h for q,h in checks)
    print(c['name'],'inputs verified',flush=True)
    items={}
    for i in c['ids']:
        if time.monotonic()-begin>c['limit']-50:break
        t=c['test']
        with torch.no_grad():
            items[str(i)]=intervention(net,ds[t[0] if t.startswith('C') else t][i],p,t,ds['prompt'])
        print(c['name'],'finished',i,round(time.monotonic()-begin,1),flush=True)
    assert all(digest(q)==h for q,h in checks)
    result=dict(c=c,items=items,seconds=time.monotonic()-begin,hashes=[h for _,h in checks])
    dest=prior.ROOT.parent/NAME/c['name']
    dest.mkdir(parents=True,exist_ok=False)
    (dest/'data.json').write_text(json.dumps(result,allow_nan=False))
    s.base.artifacts.commit()
    return result
@app.local_entrypoint()
def launch(phase:int):
    f=D/'jobs.json'
    assert digest(f)==(D/'tested').read_text()
    jobs=load(f)
    todo=[c for c in jobs if c['phase']==phase]
    assert todo and all(c['sources']==sources() and c['cases']==digest(D/'cases.json') for c in todo)
    spent=0
    if phase==2:
        assert (D/'phase1.md').exists()
        for c in jobs:
            if c['phase']==1:spent+=load(D/(c['name']+'.json'))['seconds']+100
    reserve=spent+sum(c['limit']+100 for c in todo)
    print('reserved USD',reserve*.00076,flush=True)
    assert reserve*.00076<7
    with (D/f'phase{phase}.intent').open('x') as lock:lock.write(digest(f))
    calls=[]
    for c in todo:
        j=run.spawn(c)
        (D/(c['name']+'.call')).write_text(j.object_id)
        print(c['name'],j.object_id,flush=True)
        calls.append((c,j))
    for c,j in calls:
        r=j.get(timeout=1400)
        raw=b''.join(s.base.artifacts.read_file('output/'+NAME+'/'+c['name']+'/data.json'))
        assert json.loads(raw)==r and r['c']==c
        f=D/(c['name']+'.json')
        with f.open('xb') as out:out.write(raw)
        print('verified',c['name'],len(r['items']),digest(f),r['seconds'],flush=True)
