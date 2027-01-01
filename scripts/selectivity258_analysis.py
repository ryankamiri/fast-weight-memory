"""Paired, passage-clustered audit for CoNAM 258. Operates on saved predictions only."""
import csv
import json
import hashlib
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from tokenizers import Tokenizer
from evaluation.shared.vendor.babilong.metrics import compare_answers,TASK_LABELS

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def load(p):
    return json.loads(Path(p).read_bytes())

def save(path,rows):
    with open(path,'w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def parts(tok,row,b,pred,side):
    w=np.array(pred[side+'_weights'],dtype=float)
    assert w.shape==(12,) and np.min(w)>=0 and abs(w.sum()-1)<1e-5
    mask=w>0
    stats={side+'_entropy':float(-(w[mask]*np.log(w[mask])).sum()),side+'_peak':float(w.max())}
    if 'write_weights' in pred:
        key=tok.decode(row['q']).rsplit('word for ',1)[1].split(' mentioned')[0]
        ids=tok.encode(' '+key,add_special_tokens=False).ids
        t=pred['value_start']
        assert b['ctx'][t:t+len(row['y'])-1]==row['y'][:-1]
        window=b['ctx'][t-12:t] if side=='write' else row['q'][-13:-1]
        pos=[i for i in range(12) if window[i:i+len(ids)]==ids]
        assert len(pos)==1
        stats[side+'_key_mass']=float(w[pos[0]:pos[0]+len(ids)].sum())
    return stats

def score(tok,b,index,j,pred,control,bench,label):
    def decode(ids):
        return tok.decode([i for i in ids if i not in (151645,151643)]).strip()
    row=b['rows'][j]
    ids=pred['ids']
    assert len(ids) in range(1,10 if bench=='R' else 33)
    assert all(type(v)==int and 0<=v<151936 for v in ids)
    assert not set(ids[:-1])&{151643,151645}
    target=decode(row['y'])
    tag=b['tag']
    def hit(seq):
        if bench=='B':
            return int(bool(compare_answers(target,decode(seq),decode(row['q']),TASK_LABELS[tag[:3]])))
        return int(target==decode(seq))
    assert hit(row['y'])==1
    ok=hit(ids)
    before=hit(control)
    others={decode(r['y']) for r in b['rows'] if r is not row}
    assert target not in others
    competing=int(not ok and decode(ids) in others)
    kind='correct' if ok else 'other_fact' if competing else 'empty' if not decode(ids) else 'other'
    detail=dict(bench=bench,condition=label,tag=tag,passage=index,query=j,target=target,guess=decode(ids),
        native=decode(control),hit=ok,strict=int(ids==row['y']),ended=int(ids[-1] in [151645,151643]),
        gain=int(ok>before),loss=int(ok<before),delta=ok-before,changed=int(ids!=control),competing=competing,
        outcome=kind,write_key_mass=None,read_key_mass=None)
    detail.update(parts(tok,row,b,pred,'read'))
    if bench=='R':
        detail.update(parts(tok,row,b,pred,'write'))
    else:
        detail.update({'write_'+k:v for k,v in pred['write_summary'].items()})
    return detail

def summarize(items,rng,tag):
    grouped=defaultdict(lambda:defaultdict(list))
    for x in items:
        grouped[x['tag']][x['passage']].append(x)
    dist=np.zeros(10000)
    complete=0
    n4=0
    for cell in grouped.values():
        changes=[]
        for block in cell.values():
            changes.append(sum(x['delta'] for x in block))
            if len(block)==4:
                complete+=int(all(x['hit'] for x in block))
                n4+=1
        dist+=rng.choice(changes,size=(len(changes),len(dist))).sum(0)
    lo,hi=np.percentile(dist,[2.5,97.5])
    s=dict(bench=items[0]['bench'],condition=items[0]['condition'],tag=tag,n=len(items),complete=complete,n4=n4,
           lo=float(lo),hi=float(hi))
    for key in ('hit','strict','gain','loss','delta','changed','competing','ended'):
        s[key]=sum(x[key] for x in items)
    for key in ('write_key_mass','read_key_mass','write_entropy','read_entropy','write_peak','read_peak'):
        v=[x[key] for x in items if x[key] is not None]
        s[key]=float(np.mean(v)) if v else None
    return s

def analyze(root,jobs,data,control,tokenizer):
    ds=load(data)
    baseline=load(control)
    tok=Tokenizer.from_file(str(tokenizer))
    rng=np.random.default_rng(258)
    answers=[]
    summary=[]
    evidence={}
    for c in jobs:
        name=c['name']
        bench=c['bench']
        assert sha(data)==c['data'] and sha(control)==c['control_sha'] and sha(tokenizer)==c['tokenizer_sha']
        path=root/name/'result.json'
        obj=load(path)
        assert obj['contract']==c and obj['sha']==c['pilot'] and obj['seconds']>0
        json.dumps(obj,allow_nan=False)
        evidence[name]=dict(sha256=sha(path),seconds=obj['seconds'],device=obj['device'],step=c['offset'])
        rows=ds[bench]
        labels=[x[0] for x in c['conditions']]
        for index,(b,res) in enumerate(zip(rows,obj['out'],strict=True)):
            assert set(res)==set(labels)
            assert all(len(res[key])==len(b['rows']) for key in labels)
        for label in labels:
            cell=[]
            for i,(b,res) in enumerate(zip(rows,obj['out'],strict=True)):
                for j,p in enumerate(res[label]):
                    assert len(p['rms'])==28
                    ref=baseline[bench]['native'][i][j]
                    if label=='both10':assert p['ids']==ref,(bench,i,j,'native token mismatch')
                    cell.append(score(tok,b,i,j,p,ref,bench,label))
            answers.extend(cell)
            for tag in ['all']+sorted({x['tag'] for x in cell}):
                part=[x for x in cell if tag=='all' or x['tag']==tag]
                summary.append(summarize(part,rng,tag))
    assert len(answers)==len({(x['bench'],x['condition'],x['passage'],x['query']) for x in answers})==2244
    assert Counter(x['bench'] for x in answers)=={'R':17*72,'B':17*60}
    assert len(evidence)==6
    table={(a['bench'],a['condition'],a['tag']):a for a in summary}
    def multi(k):return table['R',k,'niah_multikey_1-4k']
    def story(k):return table['B',k,'all']
    assert multi('both10')['hit']==42 and story('both10')['hit']==37
    labels=[a['condition'] for a in summary if a['tag']=='all' and a['bench']=='R']
    assert len(labels)==len(set(labels))==17
    for k in ('shuffle','reverse'):
        for b in 'RB':
            for side in ('write','read'):
                field=side+'_entropy'
                assert abs(table[b,k,'all'][field]-table[b,'both10','all'][field])<1e-5
    report=['# 258 | Local addressing selectivity after cache eviction','',
       'Automated paired audit by Codex. Both frozen specialists reproduce all 132 archived native token sequences. 2,244 new predictions on reused development panels, one checkpoint per task. No training. Changes and 95% paired bootstrap intervals below are counts across 12 four-key passages, resampled as whole passages. Secondary contrasts are exploratory.','',
       '| Condition | Single /24 | Four-key /48 | All four /12 | Other fact | Gains / losses | Change [95%] | Key mass write / read | Stories /60 |',
       '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k in labels:
        m=multi(k)
        n=table['R',k,'all']['hit']-m['hit']
        report.append(f"| {k} | {n} | {m['hit']} | {m['complete']} | {m['competing']} | {m['gain']} / {m['loss']} | {m['delta']:+} [{m['lo']:g}, {m['hi']:g}] | {m['write_key_mass']:.1%} / {m['read_key_mass']:.1%} | {story(k)['hit']} |")
    report.extend(['','## Gaps and proposed §6 use',''])
    for k,title in [('both0','Uniform weighting'),('both1','Unscaled scores'),('write0','Uniform writes only'),('read0','Uniform reads only'),('shuffle','Shuffled weights'),('reverse','Reversed rank'),('argmax','Hard selection')]:
        r=multi(k)
        desc='loss' if r['hi']<0 else 'gain' if r['lo']>0 else 'uncertain difference'
        report.append(f"- {title} relative to native. Four-key {r['delta']:+}/48 ({desc}), other-fact errors {r['competing']}/48, BABILong {story(k)['delta']:+}/60.")
    report.append('')
    if all(multi(k)['hi']<0 for k in ('both0','shuffle','reverse')):
        report.append('§6 candidate. On the frozen word specialist, learned allocation within the window contributes to selection. Both rank controls preserve the weight distribution but disrupt its assignment to token positions. Show native, uniform and shuffled results alongside completeness and competing-answer errors.')
    else:
        report.append('§6 caution. Uniform and matched-distribution controls do not consistently isolate a benefit of learned token weighting. Report the exact contrasts, keep the sweep in the appendix and narrow the mechanism claim.')
    report.append(f"Write-only vs read-only losses relative to ×10 at multipliers 0 and 1 are {[-multi(k)['delta'] for k in ('write0','write1')]} vs {[-multi(k)['delta'] for k in ('read0','read1')]} answers. These are marginal interventions on one specialist. Side effects can interact.")
    report.append('Uniform pooling retains the local term. In study 256 removing it altogether gave 9/48, 0/12 complete and 27 competing answers. Scores on stories use the original vendor metric with task breakdowns in summary.csv. Key mass uses annotations only after decoding, on the first value position and the final prompt token. Entropy is in nats. Story writes use mean entropy over full windows. The permutation is a single reproducible draw. This study cannot establish optimal scaling after retraining, since the learned scoring vector can absorb a constant factor.')
    report.append(f"Measured GPU worker seconds including loads: {sum(x['seconds'] for x in evidence.values()):.1f}. Billing unverified.")
    save(root/'summary.csv',summary)
    save(root/'answers.csv',answers)
    (root/'GAP.md').write_text('\n'.join(report)+'\n')
    (root/'receipts.json').write_text(json.dumps(evidence,indent=2))
    return {f:sha(root/f) for f in ('summary.csv','answers.csv','GAP.md','receipts.json')}
