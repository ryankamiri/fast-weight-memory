"""Same review worker, plus the tokenizer file that the placeholder ban needs."""
from scripts import modal_review1217 as rv
from jaxtyping import Bool
from scripts.modal_review1217 import modal,m,torch,json,time,Path,digest,s
NAME='review-1217b'
app=modal.App(NAME,include_source=False)
image=rv.image.add_local_file(rv.T.parent/'146_qwen3/tokenizer.json','/reviewtok.json')
def mask(model):
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file('/reviewtok.json'); v=model.config.vocab_size; bad: Bool[torch.Tensor, "v"] = torch.zeros(v,dtype=torch.bool)
    for i in range(min(v,tok.get_vocab_size())):
        w=tok.decode([i],skip_special_tokens=False).lower()
        if 'blank' in w or '_' in w or '[' in w or '…' in w or '...' in w:bad[i]=True
    return bad.to(model.device)
@app.function(image=image,**dict(m.opts,gpu='A100-40GB',max_containers=2,timeout=5400))
def run(c):
    start=time.monotonic(); s.base.artifacts.reload()
    assert digest('/review.json')==c['data'] and c['source']==digest(rv.__file__)
    ds=json.loads(Path('/review.json').read_bytes()); folder=rv.ROOT/c['name']; folder.mkdir(parents=True,exist_ok=True)
    model=rv.a.b.load(c['recipe']); rv.placeholder_mask=mask
    out=rv.work(c,model,ds,folder,s.base.artifacts.commit,{'222':'/stream222.json'})
    res=dict(contract=c,seconds=time.monotonic()-start,gpu=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated()/1e6,**out)
    (folder/'result.json').write_text(json.dumps(res)); s.base.artifacts.commit(); return res
