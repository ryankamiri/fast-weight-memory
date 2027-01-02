from scripts.modal_pair_coverage import panel,recipe,measure
from scripts.modal_training import ROOT
from evaluation.legacy.taal.explicit_selector import configure,logits
from evaluation.legacy.taal.key_cross_reader import validate_crossed
from tests.experiments.test_fixed_readout import fixture
from scripts.modal_explicit_selector import evaluate
import json


def test_panel():
    root=ROOT/'experiment_results/taal'
    small,wide=[json.loads(next(root.glob(p+'/dataset/contexts.json')).read_text()) for p in ('81_*','80_*')]
    validate_crossed(wide)
    for arm,n in [('sparse',16),('rotating',64)]:
        cs=panel(small,wide,arm)
        assert len(cs)==n+48 and recipe(arm)['steps']==512
        assert len({c['family'] for c in cs if c['split']=='train'})==n//4


def test_margin_parity():
    for arm in ('natural','explicit'):
        m,cs,b=fixture()
        for i,c in enumerate(cs):
            c.update(id=str(i),split='train',labels=[i,1-i])
        configure(m,arm)
        for flip in ([False,True] if arm=='explicit' else [False]):
            z=measure(cs,'train',lambda items:logits(m,b,cs,items,arm,flip))
            ref=evaluate(m,b,cs,'train',arm,flip)
            assert z['predictions']==ref['predictions']
            assert abs(z['answer_nll']-ref['answer_nll'])<1e-5
            assert len(z['tokens'])==4


def test_worker_end_to_end(tmp_path,monkeypatch):
    import scripts.modal_pair_coverage as w
    from types import SimpleNamespace
    import copy
    from unittest.mock import Mock
    model,cs,_=fixture()
    rows=[]
    for split in ('train','val','test'):
        for i,c in enumerate(cs*2):
            rows.append(dict(copy.deepcopy(c),id=f'{split}{i}',split=split,labels=[i%2,1-i%2]))
    model.config.lora_rank=0
    monkeypatch.setattr(model,'cuda',lambda:model)
    original=w.recipe
    patches=dict(claim=lambda *args:(SimpleNamespace(source_sha256='test'),tmp_path),
        verify_inference_checkpoint=Mock(),verify_backbone=lambda *args:{},file_sha256=lambda p:w.B16,
        checked_data=lambda *a:rows,panel=lambda small,wide,arm:small,
        diagnostic_config=Mock(),load_model=lambda *a,**kw:model,AutoTokenizer=Mock(),artifacts=Mock(),
        persist_summary=Mock(),checkpoint=Mock(),recipe=lambda arm:dict(original(arm),steps=2,milestones=[1,2]))
    for k,v in patches.items():
        monkeypatch.setattr(w,k,v)
    result=w.train.local({},dict(path='tiny',sha256='mock'),'a','b','rotating')
    assert result['target_reached'] and result['steps']==2
    assert (tmp_path/'answer-driving-traces.pt').exists()
    assert len(json.loads((tmp_path/'results.json').read_text())['final']['test']['tokens'])==8
