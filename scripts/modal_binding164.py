"""Counterfactual binding and a supervised write classifier fitted on training passages."""
from scripts import modal_select163 as g, modal_locked162 as lock
from jaxtyping import Float, Int
from scripts.modal_select163 import h,m,s,u,w,F,torch,json,time,modal,Path
import re,random,runpy
NAME='taal-164-binding-gate'
DIR=g.DIR.parent/'164_binding_gate'
ROOT=g.ROOT.parent/NAME
app=modal.App(NAME,include_source=False)
metric=Path('evaluation/shared/vendor/babilong/metrics.py')
image=h.image.add_local_file(DIR/'binding.json','/binding164.json').add_local_file(DIR/'gate.json','/gate164.json').add_local_file(metric,'/metric164.py')
def grade(tok,k,r,gen,stop,scorer):
    z=s.prior.grade(tok,k,r,gen)
    z.update(stop=stop,correct=bool(scorer['compare_answers'](r['gold'],z['text'],tok.decode(r['q']),scorer['TASK_LABELS'][k.split('-')[0]])))
    return z
@torch.no_grad()
def bind(model,c,tok,data,scorer,small):
    mem,recipe=lock.load(model,c,small)
    cp=mem[0].copy_path
    out=[]
    for i,fam in enumerate(data):
        group={}
        for v in fam:
            x: Int[torch.Tensor, "B T"] = h.tensor(model,[v['ctx']])
            recent=m.offsets(model,cp,x,c['training'])
            stable=m.offsets(model,cp,x,dict(decay=1.))
            banks=g.banks(model,mem,x,[True]*len(x.split(128,1)))
            group[v['mode']]=[]
            for r in v['queries']:
                q: Int[torch.Tensor, "R S_query"] = h.tensor(model,[r['q']])
                y=model.model.embed_tokens(q)
                a=mem[0].gate_time(F.rms_norm(y,(y.shape[-1],),eps=1e-6).mean(1)).sigmoid().item()
                st=(a*recent+(1-a)*stable,banks)
                row={'subject':r['subject']}
                for mode in ['native','full']:
                    gen,stop=m.generate(model,mem,recipe,v['ctx'],r['q'],mode,st,10)
                    row[mode]=grade(tok,'qa2',r,gen,stop,scorer)
                group[v['mode']].append(row)
        out.append(group)
        print('binding completed family',i+1,'of',len(data),flush=True)
    return out
class Gate(torch.nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.conv=torch.nn.Conv1d(dim,32,3,padding=1)
        self.out=torch.nn.Linear(32,1)
    def forward(self,x,lengths):
        z=self.conv(x.transpose(1,2))
        pad=torch.arange(z.size(-1),device=x.device)[None]>=lengths[:,None]
        return self.out(z.masked_fill(pad[:,None],-torch.inf).amax(-1)).flatten()
def inputs(model,blocks):
    lengths=h.tensor(model,[len(b) for b in blocks])
    ids=h.tensor(model,[b+[0]*(128-len(b)) for b in blocks])
    x=F.rms_norm(model.model.embed_tokens(ids).detach(),(model.config.hidden_size,),eps=1e-6)
    return x.masked_fill((torch.arange(128,device=x.device)[None]>=lengths[:,None]).unsqueeze(-1),0.),lengths
def fit(model,tok,train,p,small):
    torch.manual_seed(164)
    rng=random.Random(164)
    gate=Gate(model.config.hidden_size).to(model.device)
    opt=torch.optim.AdamW(gate.parameters(),lr=.001)
    sets=[[[],[]],[[],[]]]
    for i,row in enumerate(train):
        for width in [104,128]:
            for j in range(width,len(row),width):
                block=row[j:j+width]
                label=bool(re.search(r'\b(?:Mary|John|Sandra|Daniel) (?:went|moved|journeyed|travelled|took|picked|grabbed|dropped|left|put|discarded|got)\b',tok.decode(block)))
                sets[int(i%8==0)][int(label)].append([v%256 for v in block] if small else block)
    print('passage labels',[[len(v) for v in q] for q in sets],flush=True)
    assert all(v for q in sets for v in q)
    logs=[]
    for i in range(4 if small else 256):
        n=4 if small else 32
        batch=sum([rng.choices(v,k=n) for v in sets[0]],[])
        opt.zero_grad(set_to_none=True)
        pred=gate(*inputs(model,batch))
        target=pred.new_tensor([0]*n+[1]*n)
        loss: Float[torch.Tensor, ""] = F.binary_cross_entropy_with_logits(pred,target)
        loss.backward()
        norm: Float[torch.Tensor, ""] = torch.nn.utils.clip_grad_norm_(
            gate.parameters(), 1.0, error_if_nonfinite=True
        )
        before=gate.out.weight.detach().clone()
        opt.step()
        row=dict(step=i+1,loss=float(loss.detach()),grad=float(norm),delta=float((before-gate.out.weight.detach()).abs().max()))
        logs.append(row)
        if i in [0,15,63,127,255]:print('gate update',row,flush=True)
        if i+1 in [128,256] or small and i==3:
            path=p/f'gate-{i+1}.pt'
            torch.save(dict(gate=gate.state_dict(),opt=opt.state_dict(),rng=rng.getstate(),logs=logs),path)
            check=torch.load(path,map_location=model.device,weights_only=True)
            gate.load_state_dict(check['gate'])
            opt.load_state_dict(check['opt'])
            if not small:s.base.artifacts.commit()
    assert any(z['delta']>0 for z in logs)
    rates=[]
    with torch.no_grad():
        for blocks in sets[1]:
            z=torch.cat([gate(*inputs(model,blocks[i:i+48])) for i in range(0,len(blocks),48)])
            rates.append(float((z>=0).float().mean()))
    print('held-out negative and positive admission rates',rates,flush=True)
    return gate.eval(),logs,rates
@torch.no_grad()
def evaluate(model,c,tok,data,scorer,gate,small):
    mem,opt,recipe=m.init(model,c,small)
    del opt
    cp=mem[0].copy_path
    def flags(xs,width):
        seq=[xs[i:i+width] for i in range(0,len(xs),width)]
        z=torch.cat([gate(*inputs(model,seq[i:i+32])) for i in range(0,len(seq),32)])
        mask=(z>=0).tolist()
        mask[0]=True
        n=sum(mask)-1
        spaced={0}|{1+int((j+.5)*(len(seq)-1)/n) for j in range(n)}
        assert len(spaced)==sum(mask)
        return mask,[j in spaced for j in range(len(seq))]
    out={}
    for k,rows in data.items():
        out[k]=[]
        for i,r in enumerate(rows):
            x,q=[h.tensor(model,[r[key]]) for key in ['ctx','q']]
            y=model.model.embed_tokens(q)
            a=mem[0].gate_time(F.rms_norm(y,(y.shape[-1],),eps=1e-6).mean(1)).sigmoid()[:,:,None,None]
            ns=flags(r['ctx'],128)
            bs=flags(r['ctx'],104)
            rec=dict(ix=r['ix'],neural=ns[0],copy=bs[0])
            for key,n,b in zip(['trained','uniform'],ns,bs):
                banks=g.banks(model,mem,x,n)
                mat=a*g.offsets(model,cp,x,c,b)+(1-a)*g.offsets(model,cp,x,dict(decay=1.),b)
                gen,stop=m.generate(model,mem,recipe,r['ctx'],r['q'],'native',(mat,banks),10)
                rec[key]=grade(tok,k,r,gen,stop,scorer)
            z=r['prior']
            rec['heuristic']=grade(tok,k,r,z['ids'],z['stop'],scorer)
            out[k].append(rec)
            if i%8==0:print('gate evaluation',k,i+1,sum(ns[0]),len(ns[0]),flush=True)
    return out
def report(obj):
    out=obj['answers']
    if obj['contract']['name']=='binding':
        lines=['# Carrier and destination interventions','','Each family has two objects and two direct person questions. Counts require both the original and changed answer to be correct.','', '| System | Original object | Original person | Carrier swap | Destination swap | Irrelevant change | Both objects correct on original |','|---|---|---|---|---|---|---|']
        for mode in ['native','full']:
            pairs=[(z,i) for z in out for i in [0,1]]
            def hit(z,i,key):return z[key][i][mode]['correct']
            n=len(pairs)
            counts=[sum(hit(z,i+offset,'original') for z,i in pairs) for offset in [0,2]]
            counts.extend(sum(hit(z,i,'original') and hit(z,i,key) for z,i in pairs) for key in ['carrier','destination','irrelevant'])
            both=sum(all(hit(z,i,'original') for i in [0,1]) for z in out)
            lines.append('| '+mode+' | '+' | '.join(f'{v}/{n}' for v in counts)+f' | {both}/{len(out)} |')
            missed=eligible=0
            for z,i in pairs:
                if all(hit(z,j,'original') for j in [2,3]) and z['original'][i]['full']['correct']:
                    eligible+=1
                    missed+=not hit(z,i,'original')
            if mode=='native':gap=f'When the specialist located both people and full attention answered the object correctly, the specialist missed {missed} of {eligible} object questions. These cases narrow the failure to following the object or reading out its location. No single mechanism is isolated.'
        lines.extend(['',gap,'','Carrier swaps keep the final person locations fixed. Destination swaps keep possession fixed. An irrelevant move changes only a third person. Small constructed families, one frozen seed.'])
    else:
        lines=['# Trained write gate','','Admission on training-source validation blocks with negative and positive weak labels was %.1f%% and %.1f%%.'%tuple(x*100 for x in obj['rates']),'','| Length | N | Trained | Uniform | Prior heuristic | Gains / losses vs heuristic | Stopped | Mean neural writes |','|---|---|---|---|---|---|---|---|']
        notes=[]
        for length in [2,8,16]:
            rows=[z for k,v in out.items() if k.endswith(f'-{length}k') for z in v]
            if not rows:continue
            a,b,d=[sum(z[key]['correct'] for z in rows) for key in ['trained','uniform','heuristic']]
            diff=[int(z['trained']['correct'])-int(z['heuristic']['correct']) for z in rows]
            stopped=sum(z['trained']['stop'] for z in rows)
            lines.append(f"| {length}K | {len(rows)} | {a} | {b} | {d} | {diff.count(1)} / {diff.count(-1)} | {stopped} | {sum(sum(z['neural']) for z in rows)/len(rows):.1f} |")
            notes.append(f'{length}K gained {a-b:+d} vs equal-count uniform and {a-d:+d} vs the prior rule. '+('Selection improved over uniform.' if a>b else 'No advantage over uniform.'))
        lines.extend(['',*notes,'','The uniform control matches write counts per path. The prior heuristic may have different counts. This classifier uses passage-only weak supervision. Results are development evidence on 163 with a shared specialist.'])
    return '\n'.join(lines)+'\n'
@app.function(image=image,**dict(m.opts,timeout=2800,max_containers=2))
def run(c):
    start=time.monotonic()
    name=c['name']
    path=Path('/'+name+'164.json')
    assert c['source']==s.base.digest(__file__) and c['data']==s.base.digest(path) and c['helper']==s.base.digest(g.__file__)
    p=ROOT/name
    p.mkdir(parents=True,exist_ok=False)
    data=json.loads(path.read_text())
    tok=s.old.Tokenizer.from_file('/q3tok.json')
    scorer=runpy.run_path('/metric164.py')
    model=u.load_model().eval().requires_grad_(False)
    logs=[];rates=[]
    if name=='binding':
        answers=bind(model,c,tok,data,scorer,False)
    else:
        gate,logs,rates=fit(model,tok,data['train'],p,False)
        answers=evaluate(model,c,tok,data['data'],scorer,gate,False)
    obj=dict(contract=c,answers=answers,logs=logs,rates=rates,seconds=time.monotonic()-start)
    (p/'result.json').write_text(json.dumps(obj,allow_nan=False))
    (p/'RESULTS.md').write_text(report(obj))
    s.base.artifacts.commit()
    return obj
