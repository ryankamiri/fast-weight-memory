"""Fixed comparison panels for Ordered S, rolling KV and question-dependent stopping."""
from scripts import modal_rolling167 as a, modal_order160 as story
from scripts.modal_rolling167 import s,w,h,m,u,torch,F,modal,DIR,Path,json,time,digest,setup,fit,encode,predict,logits
NAME='taal-167-confirm-v2'
ROOT=w.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
image=a.image.add_local_file(DIR/'lock.json','/lock167.json')
def check(c):
    assert c['source']==digest(__file__) and c['runner']==digest(a.__file__)
    assert c['app']==NAME and c['steps'] in [0,192,320,384]
    assert c['name'].replace('-','').isalnum()
def nbytes(obj):
    if torch.is_tensor(obj):return obj.numel()*obj.element_size()
    if isinstance(obj,(tuple,list)):return sum(map(nbytes,obj))
    return 0

def trainrows(c,ds,extra,d):
    if c['task']=='story':
        rows=[d['train'][k][j] for k,j in story.plan(dict(runseed=c['seed'],mixed=False),d)]
        if c.get('mix'):
            for i,r in enumerate(d['ownership']['train']):
                t=r['qs'][3*r['target']+(r['supervision'] if c['mix']=='parts' else 2)]
                rows[128+i]=dict(t,ctx=r['ctx'])
        return rows
    return a.trainrows(c,ds,extra)

def restore(model,parent):
    c=parent['config']
    mem,opt,ct=setup(model,c)
    pt=(a.ROOT if c['app']==a.NAME else ROOT)/c['name']/f"step{c['steps']}.pt"
    assert digest(pt)==parent['sha']
    h.restore(pt,c,mem,opt)
    return mem,ct

def allkv(model,x):
    cache=None
    for z in x.split(512,1):
        cache=model.model(input_ids=z,past_key_values=cache,use_cache=True).past_key_values
    assert cache.get_seq_length()==x.size(1)
    return cache

def full(model,r,k,tok):
    x,q=[h.tensor(model,[r[k]]) for k in ('ctx','q')]
    st=allkv(model,x)
    ids=[]
    stop=False
    for _ in range(10):
        out=model(input_ids=q,past_key_values=st,use_cache=True,logits_to_keep=1)
        st=out.past_key_values
        q=out.logits[:,-1].argmax(1)[:,None]
        i=int(q.item())
        if i in (151643,151645):
            stop=True
            break
        ids.append(i)
    return dict(s.prior.grade(tok,k,r,ids),stop=stop)
@torch.no_grad()
def probe(model,mem,ct,c,d,extra,tok):
    out={}
    def one(r,config=c,st=None):
        z=predict(model,mem,ct,config,r,tok,st)
        z['finish']=z['text'].strip()==r['gold'] and z['stop']
        return z
    def state(r,config=c):
        return encode(model,mem,ct,config,*[h.tensor(model,[r[k]]) for k in ('ctx','q')])
    if c['panel']=='reference':
        # Frozen, unadapted head has exactly zero correction at setup.
        for k,v in d['panel'].items():
            if k.endswith(('8k','16k')):
                out[k]=[full(model,r,k,tok) for r in v]
        for k,v in d['dev'].items():
            if k.startswith('niah') and k.endswith(('1k','2k')):
                out['local-'+k]=[one(r) for r in v[:8]]
                out['full-'+k]=[full(model,r,k,tok) for r in v[:8]]
        out['pairs']=[full(model,r,'niah',tok) for r in d['pairs']]
        out['format']=[full(model,r,'niah',tok) for r in extra['format_hold']]
        out['sweep']=[full(model,r,'niah',tok) for r in d['sweep']]
    elif c['panel']=='window':
        for width in ([0,64,128,256,512] if c['path']!='local' else [64,128,256,512]):
            config=dict(c,width=width)
            out[str(width)]=[]
            for r in d['sweep']:
                st=state(r,config)
                z=one(r,config,st)
                out[str(width)].append(dict(z,bytes=nbytes(st)))
            print(c['name'],width,sum(z['hit'] for z in out[str(width)]),flush=True)
    elif c['panel']=='editing':
        for g in d['edit'][:12]:
            r=g[3]
            mat,banks,cache=state(r)
            def add(k,st):out.setdefault(k,[]).append(one(r,c,st))
            add('native',(mat,banks,cache))
            add('no_copy',(None,banks,cache))
            add('no_neural',(mat,None,cache))
            for name,alt in zip(['target','distractor'],g[4:]):
                other,neural,_=state(alt)
                add(name+'-copy',(other,banks,cache))
                add(name+'-neural',(mat,neural,cache))
    elif c['panel']=='ownership':
        for family in d['ownership']['test']:
            for v in family:
                for q in v['qs']:
                    r=dict(q,ctx=v['ctx'])
                    z=one(r)
                    out.setdefault(v['edit']+'-'+q['kind'],[]).append(z)
    elif c['task']=='format':
        for k,rows in [('prefix',d['pairs']),('format',extra['format_hold'])]:
            out[k]=[one(r) for r in rows]
    else:
        for k,rs in d['panel'].items():
            if k.startswith('qa' if c['task']=='story' else 'niah'):
                out[k]=[one(r) for r in rs]
                print(c['name'],k,sum(z['hit'] for z in out[k]),len(rs),flush=True)
    return out

@torch.no_grad()
def profile(model,parents,d):
    stats=[]
    def now():
        torch.cuda.synchronize()
        return time.monotonic()
    for parent in parents+[None]:
        if parent:
            mem,ct=restore(model,parent)
            c=parent['config']
        name=c['name'] if parent else 'full'
        for n in [1,2,4,8]:
            for i in range(4):
                r=d['panel'][f'niah_single_1-{n}k'][i]
                x,q=[h.tensor(model,[r[k]]) for k in ('ctx','q')]
                now()
                torch.cuda.reset_peak_memory_stats()
                base=torch.cuda.memory_allocated()
                t=now()
                if parent:
                    st=encode(model,mem,ct,c,x,q)
                    size=nbytes(st)
                else:
                    st=allkv(model,x)
                    size=sum(nbytes((l.keys,l.values)) for l in st.layers)
                f=now()
                prefix=q[:,:0]
                for j in range(5):
                    if parent:z=logits(model,mem,ct,c,st,q,prefix,1)
                    else:
                        y=model(input_ids=q if j==0 else prefix[:,-1:],past_key_values=st,use_cache=True,logits_to_keep=1)
                        st=y.past_key_values
                        z=y.logits
                    prefix=torch.cat([prefix,z[:,-1].argmax(1)[:,None]],1)
                    if j==0:first=now()
                end=now()
                stats.append(dict(name=name,n=n,i=i,mb=size/1e6,peak=torch.cuda.max_memory_allocated()/1e6,base=base/1e6,prefill=f-t,first=first-t,decode=(end-first)/4))
                del st,z
                if not parent:del y
        if parent:del mem,ct
    return stats

@app.function(image=image,**dict(m.opts,timeout=6300,max_containers=10))
def run(c):
    check(c)
    t=time.monotonic()
    paths=['/inputs159.json','/panels167.json','/lock167.json']
    for k,v in zip(['data','extra','locked'],paths):assert digest(Path(v))==c[k]
    ds,extra,d=[json.loads(Path(v).read_text()) for v in paths]
    model=u.load_model().eval().requires_grad_(False)
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    logs=[];checks={};rows=[]
    if c['panel']=='profile':ans=profile(model,c['parents'],d)
    else:
        if c['steps']:
            rows=trainrows(c,ds,extra,d)
            assert len(rows)==c['steps']
            mem,ct,logs,checks=fit(model,c,rows,p,s.base.artifacts.commit)
        elif c['panel']=='reference':mem,_,ct=setup(model,c)
        else:mem,ct=restore(model,c['parent'])
        d['dev']=ds['test']
        ans=probe(model,mem,ct,c,d,extra,tok)
    obj=dict(contract=c,logs=logs,checks=checks,order=w.digest(rows),seconds=time.monotonic()-t,gpu=torch.cuda.get_device_name(),answers=ans)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    s.base.artifacts.commit()
    return obj
