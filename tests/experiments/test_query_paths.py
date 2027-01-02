import json
import torch
from types import SimpleNamespace
from unittest.mock import Mock
from tests.experiments.test_fixed_readout import fixture
import scripts.modal_query_paths as w


def test_worker(tmp_path,monkeypatch):
    model,cs,_=fixture()
    tok=SimpleNamespace(encode=lambda text,**kw:[7,8],decode=str)
    rows=[dict(cs[i%2],id=str(i),key_names=['A','B'],split='test' if i<32 else 'train',labels=[i%2,1-i%2]) for i in range(40)]
    w.initialize_arm(model,'b16')
    scores,_=w.independent(model,rows[:32])
    monkeypatch.setattr(model,'cuda',lambda:model)
    parents={}
    for arm in ('sparse','rotating'):
        src=tmp_path/arm
        src.mkdir()
        (src/'contexts.json').write_text(json.dumps(rows))
        (src/'results.json').write_text(json.dumps(dict(design=dict(arm=arm),final=dict(test=scores))))
        parents[arm]=dict(path=str(src),meta='ok',contexts='ok',results='ok',sample=[str(i) for i in range(32,40)])
    mocks=dict(claim=lambda *a:(SimpleNamespace(source_sha256='local'),tmp_path),
        verify_inference_checkpoint=lambda p,h:dict(progress=dict(step=512),design=dict(arm=p.parent.name)),
        file_sha256=lambda p:'ok',diagnostic_config=Mock(),load_model=lambda *a,**kw:model,
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a,**kw:tok),artifacts=Mock(),persist_summary=Mock())
    for k,v in mocks.items():monkeypatch.setattr(w,k,v)
    for branch in ['mechanism','dialogue']:
        assert w.diagnose.local({},parents,branch)['complete']
    data=json.loads((tmp_path/'sparse-128-dialogue.json').read_text())
    assert len(data)==256
    for r in data[:8]:
        i,j=r['order']
        assert r['feedback']==(r['target'][0] if r['gold'] else r['tokens'][0])
        prompt=rows[int(r['id'])]['questions'][i]['prompt_input_ids']
        full=model(torch.tensor([prompt+r['continuation']]),state=None,use_cache=False,logits_to_keep=1)
        assert full.logits[0,-1].argmax().item()==r['tokens'][1]
    g=json.loads((tmp_path/'sparse-128-gradients.json').read_text())
    assert len(g)==8 and g[0]['metrics']['total']['all']['a']>0
    assert all(row["metrics"]["total"][k]["a"]>0 for row in g for k in ("writer","mlp","query","output"))
