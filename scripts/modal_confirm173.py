"""Paired confirmation and gate-controlled replay for study 172."""
from scripts import modal_campaign172 as a
from scripts.modal_campaign172 import torch,s,b,m,h,modal,Path,D,json,digest,time
NAME='taal-173-confirmation'
app=modal.App(NAME,include_source=False)
ROOT=a.ROOT.parent/NAME
image=a.image.add_local_file(D/'pairhold.json','/pairhold.json').add_local_file(D/'confirmdata.json','/confirm173.json')
def fit_changes(rows):
    import copy
    samples=[]
    for j,row in enumerate(rows):
        donor=next(t for t in rows[j+1:]+rows[:j] if t['gold'].split('-')[0]!=row['gold'].split('-')[0] and t['gold'].split('-')[1]!=row['gold'].split('-')[1])
        old=row['y'][:-1]
        start=next(i for i in range(row['pos'],row['pos']+15) if row['ctx'][i:i+len(old)]==old)
        swap=copy.deepcopy(row)
        swap['ctx'][start:start+len(old)]=donor['y'][:-1]
        swap.update(gold=donor['gold'],others=[row['gold']],y=donor['y'])
        samples.extend([dict(row,others=[donor['gold']]),swap])
    return samples

def check(c):
    assert c['source']==digest(__file__) and c['app']==NAME and c['name'].replace('-','').isalnum()
    a.check(c['recipe'])
    assert c['mode'] in ['gates','frozen','eval']
    assert (c['mode']=='frozen')==(c['recipe']['path'] in ['full','local'] and not c.get('sha'))
    assert c['mode']!='gates' or c['recipe']['steps']==64

def init(model,c):
    s.bank.m.read=a.read
    s.bank.m.step=lambda *args:a.update(*args,'dot')
    r=c['recipe']
    mem,opt,_=a.setup(model,r)
    logs=[]
    if c.get('sha'):
        ck=(a.ROOT.parent/'taal-174-binding' if 'binding' in c else a.ROOT)/r['name']/('step%d.pt'%r['steps'])
        assert digest(ck)==c['sha']
        logs,_=h.restore(ck,c.get('binding',r),mem,opt)
    return mem,opt,logs

def gates(model,c,ds,tok,p,commit,tiny=False):
    mem,opt,logs=init(model,c)
    r=c['recipe']
    answers={}
    checks={}
    def passed(k):
        z=a.test(model,mem,r,tok,ds[k])['native']
        hits=sum(t['exact'] for t in z)
        answers[k+str(len(logs))]=z
        print(c['name'],len(logs),k,hits,len(z),flush=True)
        if k=='two':return sum(z[i]['exact'] and z[i+1]['exact'] for i in range(0,len(z),2))>=.8*len(z)/2
        return hits>=len(z)*dict(fit=1,familiar=.9,unseen=.8,multi=.8)[k]
    stages=[('fit','fit'),('single','familiar'),('single','unseen'),('pair','two'),('four','multi')]
    history=[];last=c['last']
    cursor={k:0 for k in ds}
    for idx,(train,k) in enumerate(stages):
        ok=c['master'] if k=='fit' else passed(k)
        for j in range(2):
            if ok:break
            for t in range(2 if tiny else (16 if k=='fit' else 64)):
                sub=stages[(t//4)%idx][0] if idx and t%4==3 else train
                i=cursor[sub]%len(ds[sub])
                cursor[sub]+=4
                logs.append(a.learn(model,mem,opt,r,ds[sub][i:i+4],len(logs)+1,sub in ['pair','four']))
            yes=passed(k)
            ok=yes and (k!='fit' or last)
            if k=='fit':last=yes
        history.append([k,ok,len(logs)])
        if not ok:break
    checks[str(len(logs))]=h.save(p,c,mem,opt,logs,{})
    commit()
    ck=p/('step%d.pt'%len(logs))
    assert digest(ck)==checks[str(len(logs))] and h.restore(ck,c,mem,opt)[0]==logs
    return dict(history=history,logs=logs,answers=answers,checks=checks)

def full(model,tok,r,x,q,rows,limit):
    z=torch.cat((x,q),1)
    cache=None
    out=[]
    for j in range(limit):
        v=model(input_ids=z,use_cache=True,past_key_values=cache,logits_to_keep=1)
        cache=v.past_key_values
        assert v.logits.isfinite().all()
        z=v.logits[:,-1].argmax(-1,keepdim=True)
        out.append(z)
        if ((z==151643)|(z==r['eos'])).all():break
    answers=[]
    for row,ids in zip(rows,torch.cat(out,1).tolist()):
        stop=next((i for i,u in enumerate(ids) if u in (151643,r['eos'])),len(ids))
        text=tok.decode(ids[:stop]).strip()
        answers.append(dict(key=row['key'],gold=row['gold'],text=text,ids=ids[:stop],stop=stop<len(ids),exact=text==row['gold'] and stop<len(ids),hit=row['gold'] in text,kind=row['kind'],family=row['family'],pos=row['pos'],others=row['others']))
    return answers

@torch.no_grad()
def evaluate(model,c,ds,tok):
    r=c['recipe']
    mem,opt,logs=init(model,c)
    del opt
    if c['mode']=='frozen':
        assert mem[0].head167[-1].weight.count_nonzero()==0
        r=dict(r,controller='none')
    answers={}
    for k in c['panels']:
        rs=ds[k]
        word=k.startswith(('word','novel','swaps'))
        limit=7 if word else 26 if k.startswith('fwe') else 12
        out={}
        length=len(rs[0]['ctx'])
        size=(4 if length<=4096 else 2 if length<=16384 else 1) if word else 1
        if k in ('swaps1','swapsfit'):size=2
        for j in range(0,len(rs),size):
            rows=rs[j:j+size]
            x,q=[h.tensor(model,[t[name] for t in rows]) for name in ['ctx','q']]
            if r['path']=='full':
                z={'native':full(model,tok,r,x,q,rows,limit)}
            else:
                mat,banks,cache=a.encode(model,mem,r,x)
                variants={'native':(mat,banks,cache)}
                if k in ['swaps1','swaps2','swapsfit','wordbind512'] and c['mode']=='eval':
                    if banks:
                        variants['off']=(mat,None,cache)
                        variants['donor']=(mat,[tuple(t.roll(size//2,0) for t in ws) if ws else None for ws in banks],cache)
                        variants['unwritten']=(mat,[tuple(t[None,None].expand(len(rows),2,*t.shape) if r['banks']==2 else t[None].expand(len(rows),*t.shape) for t in l.initial.unbind()) if l.active else None for l in mem],cache)
                    if mat is not None:
                        variants['copyoff']=(None,banks,cache)
                        variants['copydonor']=(mat.roll(size//2,0),banks,cache)
                z={v:a.generate(model,mem,r,tok,st,q,rows,limit) for v,st in variants.items()}
            for v,ls in z.items():
                for t,row in zip(ls,rows):
                    if 'top' in row:t['freq']=sum(w in t['text'].lower() for w in row['top'])/3
                    if k.startswith('qa'):t['qa']=t['text'].lower().strip(' .\n').split('\n')[0]==t['gold'].lower()
                out.setdefault(v,[]).extend(ls)
        answers[k]=out
        print(c['name'],k,len(rs),sum(t['exact'] for t in out['native']),sum(t['hit'] for t in out['native']),flush=True)
    return dict(answers=answers,trained=len(logs))

@app.function(image=image,**dict(m.opts,max_containers=10,timeout=3300))
def run(c):
    check(c)
    start=time.monotonic()
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    assert digest('/confirm173.json')==c['testhash'] and digest('/data172.json')==c['recipe']['data']
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    model=b.load(c['recipe'])
    if c['mode']=='gates':
        o=gates(model,c,json.loads(Path('/data172.json').read_text()),tok,p,s.base.artifacts.commit)
    else:
        ds=json.loads(Path('/confirm173.json').read_text())
        if 'swapsfit' in c['panels']:ds['swapsfit']=fit_changes(json.loads(Path('/data172.json').read_text())['fit'])
        if 'binding' in c:
            assert digest('/pairhold.json')==c['extra']
            ds.update(json.loads(Path('/pairhold.json').read_text()))
        o=evaluate(model,c,ds,tok)
    o.update(contract=c,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
