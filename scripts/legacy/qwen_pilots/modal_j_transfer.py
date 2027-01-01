"""121. Paired continuations from report 120 with held-out transfer gates."""
from pathlib import Path
import random
import json
import time
import torch
import modal
from scripts.legacy.qwen_pilots import modal_workshop_forks as prev

p,g=prev.p,prev.g
suite=p.base.suite
NAME='taal-j-transfer-121'
DIR=prev.DIR.parent/'121_j_transfer'
app=modal.App(NAME,include_source=False)
MATCH={1201:[(0,4),(1,5),(2,3)],1202:[(0,2),(1,4),(3,5)],1203:[(0,1),(2,4),(3,5)]}
MODES=['replay','partners','partners-keys']

def shifted(rows,offset=0,extra=0):
    result=[]
    for x,y in rows:
        u=list(x)
        for j in [31,48,229,246]:
            u[j]+=offset
        if extra:
            u[216:216]=u[216-extra:216]
        result.append((u,y))
    return result

def design(tok,path,seed):
    parent=prev.panels(tok,path,seed)['original']['train']
    words=suite.OLD+suite.NEW
    tokens=[tok.encode(' '+w,add_special_tokens=False).ids for w in words]
    assert all(len(r)==1 for r in tokens)
    ids=[r[0] for r in tokens]
    def make(edges):
        result=[]
        for i,j in edges:
            repl={parent[0][1]:ids[i],parent[1][1]:ids[j]}
            for x,y in parent[:8]:
                u=x.copy()
                for t in repl:
                    assert x.count(t)==1
                    u[x.index(t)]=repl[t]
                result.append((u,repl[y]))
        return result
    edges=[tuple(sorted([ids.index(y) for x,y in parent[i:i+2]])) for i in range(0,48,8)]
    added=MATCH[seed]
    new=[(6,0),(6,3),(7,1),(7,4)]
    suite.check_training([(words[i],words[j]) for i,j in edges+added+new])
    hold=[(i,j) for i in range(6) for j in range(i+1,6) if (i,j) not in edges+added]
    assert len(hold)==6
    held=make(hold)
    train=parent+make(added)
    all8=train+make(new)
    data=dict(original=parent,augmented=train,held=held,keys=shifted(held,2),
              eight=all8,new=make([(6,4),(7,5)]),long=shifted(held,extra=128))
    for k in ['original','augmented','eight']:
        data[k+'EF']=shifted(data[k],4)
        data[k+'long']=shifted(data[k],extra=128)
    for key,rows in data.items():
        for i,(x,y) in enumerate(rows):
            text=tok.decode(x)
            letters='EF' if key.endswith('EF') else 'CD' if key=='keys' else 'AB'
            assert f'RECORDPROBE00{letters[i%2]} is: {tok.decode([y]).strip()}.' in text
            assert text.count('RECORDPROBE00'+letters[i%2])==3
            assert tok.encode(text,add_special_tokens=False).ids==x
    return data

def schedule(seed,mode,stage,steps):
    rng=random.Random(seed*10+stage)
    base=('original' if mode=='replay' else 'augmented') if stage==0 else 'eight'
    n={'original':6,'augmented':9,'eight':13}[base]
    batch=[]
    for block in range(steps//n):
        for j in rng.sample(range(n),n):
            key=base
            if stage==2 and block%2:
                key+='long'
            elif mode=='partners-keys' and (block//2 if stage==2 else block)%2:
                key+='EF'
            batch.append((key,j))
    assert len(batch)==steps
    return batch

def probe(model,mem,panels,stage,mode):
    keys=['original','augmented','held','keys','new','long']
    if stage>0:keys.append('eight')
    if stage==2:keys.append('eightlong')
    if mode=='partners-keys':keys.append('augmentedEF' if stage==0 else 'eightEF')
    return {k:p.evaluate(model,mem,panels[k]) for k in keys}

def advance(scores,stage,mode):
    required=['original' if mode=='replay' else 'augmented'] if stage==0 else ['eight']
    if mode=='partners-keys':required.append(required[0]+'EF')
    return (all(scores[k]['both']*2>=.95*len(scores[k]['target']) for k in required)
            and scores['held']['both']>=12 and (stage==0 or scores['new']['both']>=4))

def fit(model,mem,opt,panels,c,out,commit,limits=(216,260,260)):
    state=dict(contract=c,steps=[],probes=[])
    path=out/'latest.pt'
    if path.exists():
        ck=torch.load(path,map_location='cpu',weights_only=True)
        state=ck['state']
        assert state['contract']==c
        mem.load_state_dict(ck['memory'])
        opt.load_state_dict(ck['optimizer'])
        torch.set_rng_state(ck['cpu_rng'])
        if ck['cuda_rng'] is not None:
            torch.cuda.set_rng_state(ck['cuda_rng'])
        assert all(int(v['step'])==1200+len(state['steps']) for v in opt.state.values())
    mode=c['mode']
    for stage,steps in enumerate(limits):
        plan=schedule(c['seed'],mode,stage,steps)
        start=sum(limits[:stage])
        if len(state['steps'])<=start:
            if stage and not advance(state['probes'][-1]['scores'],stage-1,mode):
                break
        for i in range(max(0,len(state['steps'])-start),steps):
            key,j=plan[i]
            stat=p.update(model,mem,opt,tuple(t[8*j:8*j+8] for t in panels[key]))
            state['steps'].append(dict(stat,stage=stage,split=key,pair=j))
            if i==0 or (i+1)%36==0 or i+1==steps:
                step=len(state['steps'])
                assert all(int(v['step'])==1200+step for v in opt.state.values())
                print(c['name'],'AdamW',1200+step,stat['nll'],max(stat['delta']),flush=True)
                if i+1==steps:
                    scores=probe(model,mem,panels,stage,mode)
                    state['probes'].append(dict(step=step,scores=scores))
                    print(c['name'],stage,{k:v['both'] for k,v in scores.items()},flush=True)
                    g.save(out/f'stage-{stage}.pt',mem,opt,state)
                g.save(path,mem,opt,state)
                p.atomic_json(out/'progress.json',state)
                commit()
    return state

def host():
    b=p.base
    b.verify_inference_checkpoint(b.PARENT,p.HOST)
    tok=b.Tokenizer.from_file(str(b.PARENT/'tokenizer.json'))
    model=b.load_model(str(b.PARENT),b.diagnostic_config(b.PARENT,128),dtype=torch.float32)
    assert b.verify_backbone(model,b.PARENT)['verified_equal']
    return model.cuda().eval(),tok

def restore(model,ref):
    path=Path('/artifacts/output')/prev.NAME/ref['name']/'original/latest.pt'
    assert p.file_sha256(path)==ref['sha']
    mem=p.build(model,ref['contract']['config'])
    opt=torch.optim.AdamW(mem.parameters(),lr=.0006,betas=(.9,.95),weight_decay=0.)
    st=g.restore(path,mem,opt,ref['contract'])
    assert len(st['steps'])==1200 and opt.param_groups[0]['lr']==.0006
    return mem,opt

def reference(arm,s):
    name=f'{arm}-seed{s}-lr6e-4'
    obj=json.loads((prev.DIR/(name+'.json')).read_text())['branches']['original']
    return dict(name=name,sha=obj['sha'],contract=obj['state']['contract'])

@app.function(image=p.image,cpu=2,memory=16384,gpu='A100-40GB',volumes={'/artifacts':p.artifacts},
              timeout=1150,retries=0,max_containers=6,single_use_containers=True)
def transfer(c):
    start=time.monotonic()
    assert c['source']==p.source_fingerprint(p.ROOT)
    model,tok=host()
    data=design(tok,Path('/pilot-template.json'),c['seed'])
    assert c['digest']==p.digest(data)
    mem,opt=restore(model,c['ref'])
    panels=p.tensors(data,'cuda')
    out=Path('/artifacts/output')/NAME/c['name']
    out.mkdir(parents=True,exist_ok=True)
    before=probe(model,mem,panels,0,c['mode']) if not (out/'before.json').exists() else json.loads((out/'before.json').read_text())
    assert before['original']['both']==24
    p.atomic_json(out/'before.json',before)
    state=fit(model,mem,opt,panels,c,out,p.artifacts.commit)
    state.update(before=before,seconds=time.monotonic()-start,sha=p.file_sha256(out/'latest.pt'))
    assert p.base.verify_backbone(model,p.base.PARENT)['verified_equal']
    p.atomic_json(out/'result.json',state)
    p.artifacts.commit()
    return state
