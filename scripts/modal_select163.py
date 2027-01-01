"""Online block admission on original neural segments and independent copy windows."""
from scripts import modal_p0_159 as w
from jaxtyping import Float, Int
from scripts.modal_p0_159 import h,m,s,u,modal,Path,json,torch,F,time
NAME='taal-163-selective'
DIR=w.DIR.parent/'163_selective'
ROOT=w.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=h.image.add_local_file(DIR/'data.json','/select163.json').add_local_file(DIR/'all_counts.json','/counts163.json')
def admit(tokens,df,threshold):
    return any(df.get(g,0)>=threshold for g in zip(tokens,tokens[1:],tokens[2:]))
def schedule(tokens,width,df,threshold):
    flags=[i==0 or admit(tokens[i:i+width],df,threshold) for i in range(0,len(tokens),width)]
    others=sum(flags)-1
    control={0}|{1+int((i+.5)*(len(flags)-1)/others) for i in range(others)}
    assert len(control)==sum(flags)
    return flags,[i in control for i in range(len(flags))]
def banks(model,mem,x,flags):
    st=[(r.initial.unbind(),(0.,0.,0.)) for r in mem]
    for keep,block in zip(flags,x.split(128,1),strict=True):
        if keep:st=s.segment(model,mem,block,st,True)
    return [(v,None) for v,_ in st]
def offsets(model,cp,x,c,flags):
    windows=[]
    for i in range(0,x.size(1),104):
        if not flags[i//104]:continue
        start=max(i-16,0)
        windows.append((i,start,x[:,start:i+112]))
    out=0.
    for base in range(0,len(windows),16):
        group=windows[base:base+16]
        length=max(v.size(1) for _,_,v in group)
        ids=torch.cat([F.pad(v,(0,length-v.size(1))) for _,_,v in group],0)
        scores,toks=cp.features(model,ids)
        scores=scores.clone()
        scores[:,:,0]=scores[:,:,0]*cp.temp
        for (i,start,v),score,tokens in zip(group,scores.split(x.size(0)),toks.split(x.size(0))):
            size=v.size(1)
            score,tokens=score[:,:size],tokens[:,:size]
            lo=max(i-start,1)
            hi=min(i-start+104,size)
            if hi<=lo:continue
            p: Int[torch.Tensor, "size"] = torch.arange(size,device=x.device)
            delta=p[lo:hi,None]-p[None,:]
            mask=(delta>=1)&(delta<=12)
            keys: Float[torch.Tensor, "B C D_addr"] = F.normalize(
                score[:, None, :, 0].masked_fill(~mask[None], -torch.inf).softmax(-1) @ cp.address[v], dim=-1
            )
            w=score[:,lo:hi,1:]
            if c.get('local',False):
                top=F.max_pool1d(w.transpose(1,2),17,stride=1,padding=8).transpose(1,2)
                weights=(w-top).exp()*w.sigmoid()
            else:weights=w.softmax(1)
            weight=c['decay']**((x.size(1)-1-start-p[lo:hi])/128.)
            shifted: Float[torch.Tensor, "B 8 C D_model"] = (
                F.pad(tokens, (0, 0, 0, 7)).unfold(1, 8, 1).permute(0, 3, 1, 2)[:, :, lo:hi]
            )
            out=out+(keys*weights*weight[None,:,None]).transpose(1,2)[:,None]@shifted
    return out
@torch.no_grad()
def evaluate(model,c,tok,data,df,small=False):
    mem,opt,recipe=m.init(model,c,small)
    del opt
    cp=mem[0].copy_path
    out={}
    for task,rows in data.items():
        out[task]=[]
        for j,r in enumerate(rows):
            x,q=[h.tensor(model,[r[k]]) for k in ('ctx','q')]
            y=model.model.embed_tokens(q)
            gate=mem[0].gate_time(F.rms_norm(y,(y.shape[-1],),eps=1e-6).mean(1)).sigmoid()[:,:,None,None]
            def copy(flags):
                return gate*offsets(model,cp,x,c,flags)+(1-gate)*offsets(model,cp,x,dict(decay=1.),flags)
            n,uniform=schedule(r['ctx'],128,df,c['threshold'])
            b,even=schedule(r['ctx'],104,df,c['threshold'])
            def get(mat,bank):
                ids,stop=m.generate(model,mem,recipe,r['ctx'],r['q'],'native',(mat,bank),10)
                return dict(s.prior.grade(tok,task,r,ids),stop=stop)
            selected=banks(model,mem,x,n)
            mat=copy(b)
            full=copy([True]*len(b))
            if j==0:
                assert torch.equal(full,gate*m.offsets(model,cp,x,c)+(1-gate)*m.offsets(model,cp,x,dict(decay=1.)))
            answers={'joint':get(mat,selected),'neural_gate':get(full,selected),'uniform':get(copy(even),banks(model,mem,x,uniform))}
            if j==0 or small:
                original=banks(model,mem,x,[True]*len(n))
                answers['replay']=get(full,original)
            out[task].append(dict(ix=r['ix'],neural=n,copy=b,answers=answers))
            if j%8==0:print(c['name'],task,j,sum(n),len(n),flush=True)
    return out
@app.function(image=image,**dict(m.opts,timeout=2800,max_containers=5))
def train(c):
    start=time.monotonic()
    src=Path('/select163.json')
    assert c['data']==s.base.digest(src) and c['counts']==s.base.digest('/counts163.json') and c['source']==s.base.digest(__file__) and c['base']==s.base.digest(h.__file__)
    assert c['sha']==m.prior['C']['sha']
    df={tuple(v[:3]):v[3] for v in json.loads(Path('/counts163.json').read_text())}
    data={k:v[c['start']:c['start']+16] for k,v in json.loads(src.read_text()).items() if k.endswith('-'+str(c['length'])+'k')}
    model=u.load_model().eval().requires_grad_(False)
    ans=evaluate(model,c,s.old.Tokenizer.from_file('/q3tok.json'),data,df)
    obj=dict(contract=c,logs=[],answers=ans,seconds=time.monotonic()-start)
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
