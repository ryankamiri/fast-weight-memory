"""Matched substring evaluation, read-only."""
from scripts import modal_mone128 as s
import torch,modal,time,json
from pathlib import Path
from tokenizers import Tokenizer
app=modal.App('taal-mone128-scoring',include_source=False)
image=s.image.add_local_file(s.DIR/'tokenizer.json','/tok128.json')
@torch.no_grad()
def generate(model,mem,x,n,size=512):
    out=[]
    for b in x.split(4):
        with torch.autocast(b.device.type,dtype=torch.bfloat16,enabled=b.is_cuda):
            if mem is None:
                ids=b[:,:-n]
                kv=None
            else:
                state=s.m.encode(model,mem,b[:,:size*2],size)
                ids=b[:,size*2:-n]
            seq=[]
            for i in range(10):
                if mem is None:
                    r=model(ids,past_key_values=kv,use_cache=True,logits_to_keep=1)
                    z=r.logits[:,0]
                    kv=r.past_key_values
                else:
                    z=s.m.segment(model,mem,ids,state)[:,0]
                assert torch.isfinite(z).all()
                p=z.argmax(-1,keepdim=True)
                seq.append(p)
                ids=p if mem is None else torch.cat([ids,p],1)
            out.extend(torch.cat(seq,1).tolist())
    return out

def grade(tok,ids,y):
    ids=ids[:next((i for i,v in enumerate(ids) if v in (151643,151645)),len(ids))]
    text=tok.decode(ids)
    target=tok.decode(y).strip()
    return dict(text=text,target=target,hit=target in text,ids=ids)

@app.function(image=image,cpu=3,memory=24576,gpu='A100-40GB',timeout=450,
    volumes={'/artifacts':s.artifacts.with_mount_options(read_only=True),'/weights':s.cache.with_mount_options(read_only=True)},retries=0)
def run():
    start=time.monotonic()
    tok=Tokenizer.from_file('/tok128.json')
    folder=Path('/tmp/qwen128')
    folder.mkdir(exist_ok=True)
    (folder/'model.safetensors').symlink_to('/weights/mone128/model.safetensors')
    (folder/'config.json').write_text(s.CONFIG)
    model=s.Qwen2ForCausalLM.from_pretrained(folder,dtype=torch.bfloat16,attn_implementation='sdpa').cuda().eval()
    data=s.np.load('/panels.npz')
    results={}
    for arm in ['full']+s.ARMS:
        mem=None
        if arm!='full':
            path=Path('/artifacts/output')/s.NAME/arm/'latest.pt'
            ck=torch.load(path,map_location='cpu',weights_only=True)
            assert len(ck['steps'])==280 and ck['contract']==s.contract(arm)
            mem=s.m.build(model,717)
            mem.load_state_dict(ck['mem'])
        results[arm]={}
        for key in data.files:
            if '_' not in key or (arm!='full' and (arm=='compound')!=key.startswith('compound')):continue
            x=torch.tensor(data[key],device='cuda',dtype=torch.long)
            n=2 if key.startswith('compound') else 1
            rows=[grade(tok,ids,y) for ids,y in zip(generate(model,mem,x,n),x[:,-n:].tolist(),strict=True)]
            results[arm][key]=rows
            print(arm,key,sum(r['hit'] for r in rows),round(time.monotonic()-start),flush=True)
    return dict(results=results,seconds=time.monotonic()-start)
