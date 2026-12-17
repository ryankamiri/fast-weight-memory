"""Continue Study 188 V, preserving AdamW and the original shuffled training stream."""
from scripts import modal_selection188 as parent
from scripts.modal_selection188 import w,a,s,h,m,e,cap,torch,random,json,time,digest,Path,modal
NAME='taal-189-wide-retrieval'
app=modal.App(NAME,include_source=False)
ROOT=a.ROOT.parent/NAME

def check(c):
    base=c['origin']
    parent.check(base)
    assert base['name']=='wide-V-s17201' and base['mode']=='V'
    assert c['source']==digest(__file__) and c['app']==NAME
    assert c['start']==360 and c['end']==576 and c['interval']==36
    assert c['name']=='wide-V-360-to-576-s17201' and len(c['parent_sha'])==64

def audit(opt,i):
    assert isinstance(opt,torch.optim.AdamW)
    states=list(opt.state.values())
    assert states and all(int(t['step'])==i for t in states)
    t=max(states,key=lambda t:t['exp_avg'].numel())
    sizes=[t[k].norm().item() for k in ('exp_avg','exp_avg_sq')]
    assert min(sizes)>0
    return dict(step=i,count=len(states),moments=sizes,lrs=[g['lr'] for g in opt.param_groups])

def work(model,c,data,tests,ck,p,commit):
    base=c['origin']
    r=base['recipe']
    mem,opt,_=e.init(model,base)
    cap.widen(mem,opt)
    w.add(model,mem,opt,base)
    assert digest(ck)==c['parent_sha']
    logs=h.restore(ck,base,mem,opt)[0]
    assert len(logs)==c['start'] and len(data)==2*c['interval']
    audits=[audit(opt,len(logs))]
    print('AdamW verified',audits[0],flush=True)
    rng=random.Random(17201)
    queue=[]
    checks={}
    reports={}
    for i in range(1,c['end']+1):
        if not queue:
            queue=data.copy()
            rng.shuffle(queue)
        batch=[queue.pop(),queue.pop()]
        if i<=c['start']:continue
        log=w.train(model,mem,opt,r,batch,i)
        logs.append(log)
        if i==c['start']+1:
            assert log['delta']>0
            print('resumed',log,flush=True)
        if i%c['interval']:continue
        audits.append(audit(opt,i))
        if i in (c['start']+3*c['interval'],c['end']):
            sha=h.save(p,c,mem,opt,logs,checks.copy())
            dest=p/f'step{i}.pt'
            assert sha==digest(dest) and h.restore(dest,c,mem,opt)[0]==logs
            assert audit(opt,i)==audits[-1]
            checks[str(i)]=sha
            commit()
        ans=w.evaluate(model,mem,r,data,True)
        both=sum(x['exact'] and y['exact'] for x,y in zip(ans[::2],ans[1::2]))
        print('fit',i,sum(t['exact'] for t in ans),both,flush=True)
        diag={k:parent.test(model,mem,r,v) for k,v in tests.items()}
        reports[str(i)]=dict(answers=ans,diagnostics=diag)
        print('transfer',i,{k:sum(t['exact'] for t in rows) for k,rows in diag.items()},flush=True)
    return dict(contract=c,logs=logs,checks=checks,audits=audits,reports=reports)

@app.function(image=parent.image,**dict(m.opts,max_containers=1,timeout=900))
def run(c):
    check(c)
    start=time.monotonic()
    s.base.artifacts.reload()
    base=c['origin']
    ck=parent.ROOT/base['name']/'step360.pt'
    assert digest('/micro187.json')==base['origin']['data'] and digest('/tests188.json')==base['tests']
    data=json.loads(Path('/micro187.json').read_bytes())['C']
    tests=json.loads(Path('/tests188.json').read_bytes())
    p=ROOT/c['name']
    p.mkdir(parents=True,exist_ok=False)
    o=work(a.b.load(base['recipe']),c,data,tests,ck,p,s.base.artifacts.commit)
    o['seconds']=time.monotonic()-start
    (p/'result.json').write_text(json.dumps(o,allow_nan=False))
    s.base.artifacts.commit()
    return o
