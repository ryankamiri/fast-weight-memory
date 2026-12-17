"""Review follow-up to study 250. Claude for Ryan. Frozen F, no training, exploratory on the scored 249 panel.
Explanation under test: F writes strongly only where a value starts in its trained sentence, at layers 15 to 21.
Predictions, fixed before any of these outputs existed.
A. Possessive wording: a fixed x3 spike on the first value token in layers 15-21 recovers much of the loss. A flat x3 does worse.
B. Value before key: strength alone does not help, because the address cannot know the key yet. Address plus strength does.
C. Block edge: native strength is low there too, and strength alone recovers part of the loss.
D. Finishes the strength controls for passages 27 to 32 (1 to 26 ran locally)."""
import inspect,json,textwrap,time
from pathlib import Path
from unittest.mock import patch
from scripts import modal_write_transfer250 as w
from scripts.modal_write_transfer250 import prior,a,torch,s,m,modal,digest
rv=prior.rv; NAME='review-1217e'; T=rv.T
app=modal.App(NAME,include_source=False)
image=w.image.add_local_file(T/'strength.eta.pt','/eta250.pt')
MID=range(15,22)

def reader(net):
    src=textwrap.dedent(inspect.getsource(rv.Neural.read)); assert src.count('return sc[0,-1],aux[0]')==1
    scope=dict(rv.__dict__); exec(src.replace('return sc[0,-1],aux[0]','return sc[0]'),scope)
    @torch.no_grad()
    def exact(bank,q,y):
        """[tokens right before the first miss under teacher forcing, length with end token]. Equal means greedy output is exact."""
        p=scope['read'](net,bank,q,y[:-1]).argmax(-1).tolist(); return [next((i for i,(u,v) in enumerate(zip(p,y)) if u!=v),len(y)),len(y)]
    return exact

@torch.no_grad()
def run(net,enc,ctx,spans,donors):
    N=net.N; take={}
    for j,(i,n) in enumerate(spans):
        assert i//512==(i+n-1)//512; take.setdefault(i//512,[]).append((j,i%512,n))
    st={k:[None]*N for k in donors}; cap={}; up=a.update; c=0
    def apply(W,mu,k,v,eta,beta,loss):
        nonlocal c
        b,l=divmod(c,N); c+=1; slots=take.get(b,[]); rows=(k,v,eta)
        for j,o,n in slots: cap[j,l]=tuple(x[:,:,o:o+n].clone() for x in rows)
        for lab,f in donors.items():
            old=st[lab][l]
            if old is None:
                if not slots: continue
                old=(W,mu)
            z=[x.clone() for x in rows] if slots else rows
            for j,o,n in slots:
                for x,y in zip(z,f(j,l,cap[j,l])): x[:,:,o:o+n]=y
            st[lab][l]=up(*old,*z,beta,loss)
        return up(W,mu,k,v,eta,beta,loss)
    with patch.object(a,'update',apply): native=enc(ctx)
    assert len(cap)==N*len(spans)
    return native,cap,{k:[x[0] for x in v] for k,v in st.items()}

def prepare(raw,tok):
    data=w.align(raw['panel'],tok); edge=[]
    for b,r in zip(data,raw['panel']):
        vf=r['variants']['value-first']; sp=[(w.unique(vf,q['y'][:-1]),len(q['y'])-1) for q in b['rows']]
        b['vf'],b['v']=vf,sp if all(i//512==(i+n-1)//512 for i,n in sp) else None
    for b in raw['edge']:
        x,y=b['ctx'],b['row']['y'][:-1]; i=next(p for p in range(0,len(x),512) if x[p:p+len(y)]==y)
        edge.append(dict(ctx=x,row=b['row'],sp=[(i,len(y))],irrelevant=b['irrelevant']))
    return data,edge

def work(net,data,edge,E,report,finish,keep):
    N=net.N; exact=reader(net); dev=net.dev
    E=[{k:{q:x.to(dev) for q,x in v.items()} for k,v in g.items()} for g in E]
    def others(skip): return [(mm,j) for mm in range(len(data)) if mm!=skip for j in range(len(data[mm]['o']))]
    def template(skip):
        t={}
        for l in range(N):
            for p in range(8):
                z=[E[mm]['o'][j,l][:,:,p] for mm,j in others(skip) if data[mm]['o'][j][1]>p]
                if z: t[l,p]=torch.stack(z).mean(0)
        return lambda l,x:torch.stack([t[l,p] if (l,p) in t else x[:,:,p] for p in range(x.size(2))],2)
    def gain(l,e,g,first=False,mid=False):
        if mid and l not in MID: return e
        y=e.clone(); y[:,:,:1 if first else None]*=g; return y
    only=lambda f:lambda j,l,r:(r[0],r[1],f(j,l,r[2]))
    res=dict(A=[],B=[],C=[],D=[])
    Tm=template(None)
    for n,b in enumerate(edge):
        row=b['row']; ask=lambda bank:exact(bank,row['q'],row['y'])
        real,cap,_=run(net,lambda c:prior.prefix_state(net,c,'real',b['irrelevant']),b['ctx'],b['sp'],{})
        D=dict(average_strength=only(lambda j,l,e:Tm(l,e)),real_strength=only(lambda j,l,e:cap[j,l][2]),real_address=lambda j,l,r:(cap[j,l][0],r[1],r[2]),
               address_average=lambda j,l,r:(cap[j,l][0],r[1],Tm(l,r[2])),real_span=lambda j,l,r:cap[j,l])
        nat,ncap,S=run(net,net.prefill,b['ctx'],b['sp'],D); r=dict(native=ask(nat),real_context=ask(real),**{k:ask(v) for k,v in S.items()})
        r['_eta']=[float(torch.stack([c[0,l][2][0,:,0].mean() for l in MID if l<N] or [c[0,0][2].mean()]).mean()) for c in (ncap,cap)]
        res['C'].append(r); report('C',n+1)
        if n%24==23: keep(res)
    for n,b in enumerate(data):
        Tn=template(n); ask=lambda bank:[exact(bank,q['q'],q['y']) for q in b['rows']]
        D=dict(spike3_mid=only(lambda j,l,e:gain(l,e,3,True,True)),flat3_mid=only(lambda j,l,e:gain(l,e,3,False,True)),flat3_all=only(lambda j,l,e:gain(l,e,3)),
               average_mid=only(lambda j,l,e:Tn(l,e) if l in MID else e))
        if n in finish:
            o,wr,ps=E[n]['o'],E[n]['w'],E[n]['p']; oth=others(n); size=[k for _,k in b['o']]
            ratio=[sum(E[q]['o'][j,l].sum((0,2,3)) for q,j in oth)/sum(E[q]['p'][j,l].sum((0,2,3)) for q,j in oth) for l in range(N)]
            glob=float(sum(E[q]['o'][j,l].sum() for q,j in oth for l in range(N))/sum(E[q]['p'][j,l].sum() for q,j in oth for l in range(N)))
            far=[next(((q,z) for d in range(1,len(data)) for q in [(n+d)%len(data)] for z in range(4) if data[q]['o'][z][1]==size[j]),None) for j in range(4)]
            def first(j,l,e): y=e.clone(); y[:,:,0]=o[j,l][:,:,0]; return y
            def rest(j,l,e): y=o[j,l].clone(); y[:,:,0]=e[:,:,0]; return y
            D2=dict(matched=lambda j,l,e:o[j,l],wrong_key=lambda j,l,e:wr[j,l],other_fact=lambda j,l,e:E[far[j][0]]['o'][far[j][1],l] if far[j] else e,average=lambda j,l,e:Tn(l,e),
                    layer_head=lambda j,l,e:e*ratio[l][None,:,None,None],one_number=lambda j,l,e:e*glob,first_token=first,later_tokens=rest,
                    layers15_21=lambda j,l,e:o[j,l] if l in MID else e,other_layers=lambda j,l,e:e if l in MID else o[j,l])
            nat,_,S=run(net,net.prefill,b['pos'],b['p'],{k:only(f) for k,f in D2.items()}); r=dict(possessive=ask(nat),**{k:ask(v) for k,v in S.items()})
            nat,_,S=run(net,net.prefill,b['orig'],b['o'],dict(original_weakened=only(lambda j,l,e:ps[j,l]))); r.update(original=ask(nat),original_weakened=ask(S['original_weakened'])); res['D'].append([n,r])
        nat,_,S=run(net,net.prefill,b['pos'],b['p'],D); res['A'].append(dict(native=ask(nat),**{k:ask(v) for k,v in S.items()}))
        if b['v']:
            _,cap,_=run(net,net.prefill,b['orig'],b['o'],{})
            D=dict(average_strength=only(lambda j,l,e:Tn(l,e)),address=lambda j,l,r:(cap[j,l][0],r[1],r[2]),address_average=lambda j,l,r:(cap[j,l][0],r[1],Tn(l,r[2])),joint=lambda j,l,r:cap[j,l])
            nat,_,S=run(net,net.prefill,b['vf'],b['v'],D); res['B'].append(dict(native=ask(nat),**{k:ask(v) for k,v in S.items()}))
        else: res['B'].append(None)
        report('A,B,D',n+1)
        if n%8==7: keep(res)
    return res

@app.function(image=image,**dict(m.opts,gpu='A100-40GB',max_containers=1,timeout=1500,retries=0))
def job(c):
    from tokenizers import Tokenizer
    start=time.monotonic(); assert c['source']==digest(__file__) and c['eta']==digest('/eta250.pt') and c['base']['data']==digest('/panel249.json')
    base=c['base']; prior.check(base); s.base.artifacts.reload(); dest=rv.ROOT/'strength-e'; dest.mkdir(parents=True,exist_ok=True)
    data,edge=prepare(json.loads(Path('/panel249.json').read_bytes()),Tokenizer.from_file('/tokenizer250.json'))
    net,checks=prior.protected(a.b.load(base['baseline']['contract']['recipe']),base)
    def report(tag,n):
        if n%8==0 or n==1: print(tag,n,round(time.monotonic()-start),flush=True)
        if time.monotonic()-start>1400: raise TimeoutError('time budget')
    def keep(r): (dest/'partial.json').write_text(json.dumps(r)); s.base.artifacts.commit()
    r=work(net,data,edge,torch.load('/eta250.pt',map_location='cpu'),report,set(c['finish']),keep)
    for p,sha in checks: assert digest(p)==sha
    r=dict(contract={k:v for k,v in c.items() if k!='base'},seconds=time.monotonic()-start,**r); (dest/'result.json').write_text(json.dumps(r)); s.base.artifacts.commit(); return r

@app.local_entrypoint()
def launch():
    base=json.loads((prior.T/'locked.json').read_bytes())['panel-neural']
    c=dict(source=digest(__file__),eta=digest(T/'strength.eta.pt'),base=base,finish=list(range(26,32)))
    with (T/'strength-e.intent').open('x') as f: f.write(c['source'])
    call=job.spawn(c); (T/'strength-e.call').write_text(call.object_id); print('submitted',call.object_id,flush=True)
    r=call.get(timeout=1700); (T/'strength-e.json').write_text(json.dumps(r)); print('saved',r['seconds'],flush=True)
