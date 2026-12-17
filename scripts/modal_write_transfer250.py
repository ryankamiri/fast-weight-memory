"""Frozen F. Intervene at the input of the writer, with the native reader unchanged."""
import json
import time
from pathlib import Path
from unittest.mock import patch
from scripts import modal_replication249 as prior
from scripts.modal_replication249 import a, torch, s, m, modal, digest

NAME = 'taal-250-wording-write-transfer'
T = prior.T.parent / '250_write_transfer'
ROOT = prior.ROOT.parent / NAME
app = modal.App(NAME, include_source=False)
image = prior.image.add_local_file(T.parent/'146_qwen3/tokenizer.json','/tokenizer250.json')
arms = {'address':'k', 'value':'v', 'strength':'e', 'address_value':'kv', 'joint':'kve'}
labels = ['original','possessive', *arms, 'wrong_joint', 'wrong_address','wrong_value','reverse']

def unique(ctx, part):
    i, = [j for j,t in enumerate(ctx) if t==part[0] and ctx[j:j+len(part)]==part]
    return i

def align(panel, tok):
    keys = []
    for b in panel:
        ks = []
        for row in b['rows']:
            word = tok.decode(row['q']).split('word for ')[1].split(' mentioned')[0]
            ks.append(tok.encode(' '+word, add_special_tokens=False).ids)
        keys.append(ks)
    built = []
    for n,b in enumerate(panel):
        orig = b['variants']['original']
        pos = b['variants']['possessive']
        wrong = orig.copy()
        chosen = []
        o,p = [],[]
        for key,row in zip(keys[n],b['rows'],strict=True):
            start = unique(orig,key)
            unique(pos,key)
            donor = next(w for j,ks in enumerate(keys) if j!=n for w in ks if len(w)==len(key) and w not in keys[n] and w not in chosen)
            chosen.append(donor)
            wrong[start:start+len(key)] = donor
            target = row['y'][:-1]
            i,j = unique(orig,target),unique(pos,target)
            assert i//512==j//512==(i+len(target)-1)//512==(j+len(target)-1)//512
            assert start+len(key)<=i
            o.append([i,len(target)])
            p.append([j,len(target)])
        assert all(wrong[i:i+v]==orig[i:i+v] for i,v in o)
        assert len(set(i for i,v in o))==len(o)==4
        built.append(dict(orig=orig,pos=pos,wrong=wrong,o=o,p=p,rows=b['rows'],k=b['k']))
    return built

@torch.no_grad()
def intervene(net,ctx,spans,donors):
    """Capture final K,V,eta rows and evolve parallel recipient states after each patch."""
    take = {}
    for j,(i,size) in enumerate(spans):
        off = i%512
        assert off+size<=512
        take.setdefault(i//512,[]).append((j,off,size))
    states = {label:[None]*net.N for label in donors}
    captured = {}
    update = a.update
    index = 0
    def apply(w,mu,k,v,eta,beta,loss):
        nonlocal index
        block,layer = divmod(index,net.N)
        index += 1
        assert loss=='dot'
        slots = take.get(block,[])
        rows = (k,v,eta)
        for j,off,size in slots:
            captured[j,layer] = tuple(x[:,:,off:off+size,:].clone() for x in rows)
        native = update(w,mu,k,v,eta,beta,loss)
        for label,(donor,fields) in donors.items():
            old = states[label][layer]
            if old is None and not slots:
                continue
            if old is None:
                old = (w,mu)
            changed = list(rows)
            for z,field in enumerate('kve'):
                if slots and field in fields:
                    copy = rows[z].clone()
                    for j,off,size in slots:
                        src = donor[j,layer][z]
                        dest = copy[:,:,off:off+size,:]
                        assert src.shape==dest.shape
                        dest.copy_(src)
                    changed[z] = copy
            states[label][layer] = update(*old,*changed,beta,loss)
        return native
    with patch.object(a,'update',apply):
        native = net.prefill(ctx)
    assert index==net.N*((len(ctx)+511)//512) and len(captured)==net.N*len(spans)
    return native,captured,{label:[x[0] for x in layers] for label,layers in states.items()}

@torch.no_grad()
def evaluate(net,b):
    orig,source,_ = intervene(net,b['orig'],b['o'],{})
    _,wrong,_ = intervene(net,b['wrong'],b['o'],{})
    donors = {label:(source,spec) for label,spec in arms.items()}
    donors.update(wrong_joint=(wrong,'kve'),wrong_address=(wrong,'k'),wrong_value=(wrong,'v'))
    pos,changed,states = intervene(net,b['pos'],b['p'],donors)
    _,_,reverse = intervene(net,b['orig'],b['o'],{'reverse':(changed,'kve')})
    banks = dict(original=orig,possessive=pos,**states,**reverse)
    assert list(banks)==labels
    return {k:[net.ask(v,row['q'],cap=9) for row in b['rows']] for k,v in banks.items()}

@app.function(image=image,**dict(m.opts,gpu='A100-40GB',max_containers=1,timeout=1200,retries=0))
def run(c):
    from tokenizers import Tokenizer
    start=time.monotonic()
    assert c['src']==digest(__file__) and c['previous']==digest(prior.__file__)
    base=c['base']
    prior.check(base)
    assert base['name']=='panel-neural' and base['data']==digest('/panel249.json')
    s.base.artifacts.reload()
    dest=ROOT/'transfer'
    dest.mkdir(exist_ok=True,parents=True)
    assert not (dest/'results.json').exists()
    raw=json.loads(Path('/panel249.json').read_bytes())['panel']
    assert digest('/tokenizer250.json')==c['tokenizer']
    data=align(raw,Tokenizer.from_file('/tokenizer250.json'))
    assert len(data)==32 and c['name']==NAME
    model=a.b.load(base['baseline']['contract']['recipe'])
    net,checks=prior.protected(model,base)
    assert net.N==28 and net.r['chunk']==512 and net.r['banks']==1
    print('verified',[(p.name,v[:12]) for p,v in checks],flush=True)
    results=[]
    for i,b in enumerate(data):
        results.append(evaluate(net,b))
        assert len(results[-1])==len(labels)
        if i<2 or (i+1)%4==0: print('completed layouts',i+1,'of',len(data),round(time.monotonic()-start,2),flush=True)
        if time.monotonic()-start>1140: raise TimeoutError('stop at local time budget')
    for p,sha in checks: assert digest(p)==sha
    result=dict(contract=c,outputs=results,seconds=time.monotonic()-start,peak_mb=torch.cuda.max_memory_allocated()/1e6)
    (dest/'results.json').write_text(json.dumps(result,allow_nan=False))
    s.base.artifacts.commit()
    return result

@app.local_entrypoint()
def launch():
    c=json.loads((T/'contract.json').read_bytes())
    assert c['src']==digest(__file__) and c['previous']==digest(prior.__file__)
    assert (T/'tested.sha').read_text().strip()==digest(T/'contract.json')
    with (T/'launch.intent').open('x') as f:
        f.write(digest(T/'contract.json'))
    job=run.spawn(c)
    with (T/'launch.call').open('x') as f: f.write(job.object_id)
    print('submitted',job.object_id,flush=True)
    result=job.get(timeout=1450)
    raw=b''.join(s.base.artifacts.read_file('output/'+NAME+'/transfer/results.json'))
    assert json.loads(raw)==result and result['contract']==c
    assert len(result['outputs'])==32 and all(list(r)==labels and all(len(answers)==4 for answers in r.values()) for r in json.loads(raw)['outputs'])
    with (T/'results.json').open('xb') as f: f.write(raw)
    print('verified',digest(T/'results.json'),result['seconds'],flush=True)
