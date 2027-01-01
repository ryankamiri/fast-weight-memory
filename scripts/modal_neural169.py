"""Neural-only pilots. Every trainable system excludes ordered copying."""
from scripts import modal_pairs168 as parent
from jaxtyping import Float
from scripts.modal_pairs168 import a,m,u,h,s,write,torch,F,modal,random,Path,time,json,digest,orig
NAME='taal-169-neural'
DIR=parent.DIR.parent/'169_neural'
ROOT=parent.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=orig.image.add_local_file(DIR/'panels.json','/panels169.json')
def check(c):
    assert c['source']==digest(__file__) and c['base']==digest(a.__file__) and c['original']==digest(orig.__file__)
    assert c['path']=='neural' and c['width'] in (0,128) and c['controller']=='none' and c['chunk']==128
    assert c['name'].replace('-','').isalnum() and c['steps']<=480
    assert c['mode'] in ['keys','fixed','vary','magic','tune','final','full','swa']
def gen(tok,mode,d,i,dev=False):
    rng=random.Random(169000000+100000*d+10000*dev+i)
    def ids(x):return tok.encode(x,add_special_tokens=False).ids
    def code():
        while True:
            v=''.join(str(rng.randrange(10)) for _ in range(d))
            if (int(v)%7==0)==dev:return v
    length=384 if dev else rng.choice([256,256,384,512])
    varied=mode=='vary'
    magic=mode=='magic' or varied and i%3==2
    key='amber' if not (magic or varied) else rng.choice(['silver','forest','candle','gold','cotton','winter'])
    tmpl='The secret number for {} is {}.'
    ask='What is the secret number for {}? The number is'
    if magic:
        tmpl='One of the special magic numbers for {} is: {}.'
        ask='What is the special magic number for {0} mentioned in the provided text? The special magic number for {0} mentioned in the provided text is'
    elif varied and i%3==1:
        tmpl='The code assigned to {} is {}.'
        ask='Which code was assigned to {}? Code:'
    filler=' The grass is green. The sky is blue.'
    if varied:filler=rng.choice([filler,' The park is quiet. It is a sunny day.',' The river flows past the old town.'])
    if magic:filler='The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again.\n'
    f=ids(filler)*90
    pos=rng.choice([0,16,48,64]) if varied else 0
    def row(text,key,v,j):
        x=f[:pos]+ids(text)
        assert len(x)<length-128
        return dict(ctx=x+f[:length-len(x)],q=ids(ask.format(key)),gold=v,ix=i*4+j,y=ids(v)+[151645])
    if mode=='keys':
        v,w=code(),code()
        while v==w:w=code()
        out=[]
        for j,(v1,v2) in enumerate([(v,w),(w,v)]):
            text=tmpl.format('amber',v1)+' '+tmpl.format('silver',v2)
            for k,(name,y) in enumerate([('amber',v1),('silver',v2)]):out.append(row(text,name,y,2*j+k))
        assert len(set(len(r['q']) for r in out))==1
        return out
    return [row(tmpl.format(key,v),key,v,j) for j in range(4) for v in [code()]]

def batch(model,rows,k,small):
    z=h.tensor(model,[r[k] for r in rows])
    return z%256 if small else z
def state(model,mem,c,x):
    bank=write(model,mem,x,128)[1]
    return None,bank,a.prefill(model,x,c['width'])

@torch.no_grad()
def evaluate(model,mem,ct,c,rows,tok,small=False,probes=False):
    ans=[]
    for r0 in rows:
        r=dict(r0)
        if small:
            for k in ('ctx','q'):r[k]=[i%256 for i in r[k]]
        if c['mode']=='full':z=orig.b.full(model,r,'niah',tok)
        else:
            x=batch(model,[r],'ctx',small)
            st=state(model,mem,c,x) if c['mode']!='swa' else (None,None,a.prefill(model,x,128))
            z=a.predict(model,mem,ct,c,r,tok,st)
            if probes:
                z['off']=a.predict(model,mem,ct,c,r,tok,(None,None,st[2]))['text']
        z['exact']=z['text'].strip()==r['gold']
        z['prefix']=next((j for j,(v,w) in enumerate(zip(r['gold'],z['text'].strip())) if v!=w),min(len(r['gold']),len(z['text'].strip())))
        ans.append(z)
    print(c['name'],len(ans),sum(z['exact'] for z in ans),sum(z['prefix'] for z in ans),flush=True)
    return ans

def work(model,c,p,tok,ds,commit,ck=None,small=False):
    mem,opt,ct=a.setup(model,c)
    assert not any(t.requires_grad for t in mem[0].copy_path.parameters())
    logs=[];checks={};out={}
    if ck:
        assert digest(ck)==c['sha']
        logs,_=h.restore(ck,c['parent'],mem,opt)
    if c['mode']=='swa':
        for param in mem[0].head167.parameters():param.data.zero_()
    base=len(logs)
    for i in range(c['steps']):
        mode=c['mode']
        d=2 if mode=='keys' else min(7,3+i//c['block'])
        if mode=='tune':
            rows=[ds['train'][j] for j in c['order'][i]]
            d=7
        else:rows=gen(tok,mode,d,i)
        x,q,y=[batch(model,rows,k,small) for k in ('ctx','q','y')]
        assert y.shape[1]==d+1
        for g in opt.param_groups:g['lr']=g['peak']*c['rate']
        opt.zero_grad(set_to_none=True)
        st=state(model,mem,c,x)
        z=a.logits(model,mem,ct,c,st,q,y[:,:-1],d+1)
        losses=F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none').reshape(y.shape)
        loss: Float[torch.Tensor, ""] = losses.mean()
        if c.get('contrast'):
            index=torch.arange(len(rows),device=y.device)
            val=z[index,0,y[:,0]]
            loss=loss+F.softplus(z[index,0,y[index^1,0]]-val).mean()
        loss.backward()
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
            mem.parameters(), 1.0, error_if_nonfinite=True
        )
        before=mem[-1].initial.detach().clone()
        opt.step()
        logs.append(dict(step=len(logs)+1,d=d,loss=loss.item(),value=losses[:,:-1].mean().item(),delta=(before-mem[-1].initial).abs().max().item(),norm=norm.item(),gold=[r['gold'] for r in rows]))
        del z,st,loss,losses
        if i<2 or (i+1)%32==0:print(c['name'],logs[-1],flush=True)
        if i+1==c['steps'] or (mode in ('fixed','vary','magic') and (i+1)%c['block']==0) or (mode=='tune' and i+1==c['steps']//2):
            sha=h.save(p,c,mem,opt,logs,checks.copy())
            commit()
            assert h.restore(p/f'step{len(logs)}.pt',c,mem,opt)==(logs,checks)
            checks[str(len(logs))]=sha
            if mode!='tune':
                for split,b in [('train',False),('new',True)]:
                    rows=sum([gen(tok,mode,d,j if b else i-j,b) for j in range(1 if small else 4)],[])
                    out[split+str(d)]=evaluate(model,mem,ct,c,rows,tok,small,mode=='keys' and b)
    if c['steps']:assert max(r['delta'] for r in logs[base:])>0
    for key in c['panels']:
        out[key]=evaluate(model,mem,ct,c,ds[key],tok,small)
    return dict(contract=c,answers=out,logs=logs[base:],checks=checks)

@app.function(image=image,**dict(m.opts,max_containers=8,timeout=2400))
def run(c):
    check(c)
    t=time.monotonic()
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    assert digest(Path('/panels169.json'))==c['data']
    ds=json.loads(Path('/panels169.json').read_text())
    ck=ROOT.parent/c['parent']['app']/c['parent']['name']/f"step{c['resume']}.pt" if 'sha' in c else None
    o=work(u.load_model().eval().requires_grad_(False),c,p,s.old.Tokenizer.from_file('/q3tok.json'),ds,s.base.artifacts.commit,ck)
    o['seconds']=time.monotonic()-t
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
