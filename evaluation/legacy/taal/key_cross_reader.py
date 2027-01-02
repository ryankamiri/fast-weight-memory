"""Cross record names independently with every value pair."""
from collections import Counter
from evaluation.legacy.taal.independent_reader import build_dataset,pair_splits

KEY_SETS={'train':[0,1],'val':[0,1,2,3],'test':[0,1,4,5]}


def build_crossed_dataset(tokenizer):
    contexts=build_dataset(tokenizer,KEY_SETS)
    for c in contexts:
        c['key_set']=int(c['key_names'][0][-3:-1])
        c['key_condition']='same-key' if c['key_set'] in KEY_SETS['train'] else 'new-key'
    validate_crossed(contexts)
    return contexts


def validate_crossed(contexts):
    assert len(contexts)==320 and len({c['id'] for c in contexts})==320
    for split,pairs in pair_splits().items():
        rows=[c for c in contexts if c['split']==split]
        counts=Counter((tuple(c['value_pair']),c['key_set']) for c in rows)
        assert set(counts)=={(pair,k) for pair in pairs for k in KEY_SETS[split]}
        assert set(counts.values())=={4}
        for pair,k in counts:
            group=[c for c in rows if tuple(c['value_pair'])==pair and c['key_set']==k]
            assert {(c['assignment_index'],tuple(c['fact_order'])) for c in group}=={(a,o) for a in (0,1) for o in ((0,1),(1,0))}
        for k in KEY_SETS[split]:
            for slot in (0,1):
                hist=Counter(c['labels'][slot] for c in rows if c['key_set']==k)
                assert len(hist)==8 and len(set(hist.values()))==1
        for c in rows:
            assert c['key_condition']==('same-key' if c['key_set'] in (0,1) else 'new-key')
            assert c['key_names']==[f"RECORDPROBE{c['key_set']:02d}{s}" for s in ('A','B')]
    sets={s:{tuple(c['value_pair']) for c in contexts if c['split']==s} for s in KEY_SETS}
    assert not(sets['train']&sets['val'] or sets['train']&sets['test'] or sets['val']&sets['test'])
    assert set(KEY_SETS['val'])-set(KEY_SETS['train'])=={2,3}
    assert set(KEY_SETS['test'])-set(KEY_SETS['train'])=={4,5}
