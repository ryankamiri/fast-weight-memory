"""Codex offline data audit. Run with numpy, tokenizers and wonderwords==2.2.0."""
import csv
import json
from collections import Counter
from pathlib import Path
from importlib.metadata import version
import random
import re
import hashlib
import numpy as np
import wonderwords
from tokenizers import Tokenizer

base = Path(__file__).resolve().parents[3] / "experiment_results/taal/128_mone_data"
tok = Tokenizer.from_file(str(base / "tokenizer.json"))
for file in ("panels.npz", "tokenizer.json"):
    print(file, hashlib.sha256((base / file).read_bytes()).hexdigest())
data = np.load(base / "panels.npz")
train = {}
for split in ("compound", "compound_seen", "compound_novel"):
    keys, values, targets, slots, crossing = [], [], [], [], 0
    for row in data[split]:
        prefix = tok.decode(row[:1024].tolist())
        q = tok.decode(row[1024:-2].tolist())
        answer = tok.decode(row[-2:].tolist()).strip()
        facts = re.findall(r"special magic words for (\S+) is: (\S+)\.\n", prefix)
        assert len(facts) == 4
        key = re.search(r"word for (\S+) mentioned", q)[1]
        i = facts.index((key, answer))
        slots.append(i+1)
        keys.append(key)
        targets.append(answer)
        values.extend(v for _, v in facts)
        left = tok.decode(row[:512].tolist())
        right = tok.decode(row[512:1024].tolist())
        marker = f"One of the special magic words for {key} is: {answer}."
        crossing += marker not in left and marker not in right
    print(split, len(keys), "query slots", sorted(Counter(slots).items()), "queried sentences crossing boundary", crossing)
    for name, items in (("queried keys",keys), ("all values",values), ("answers",targets),
                        ("adj",[x.split("-")[0] for x in targets]), ("noun",[x.split("-")[1] for x in targets]),
                        ("binding",list(zip(keys,targets)))):
        train.setdefault(name,set(items))
        print(name, "distinct",len(set(items)), "rows/items seen in train",sum(x in train[name] for x in items), "max frequency", max(Counter(items).values()))
print("Wonderwords", version("wonderwords"))
assert version("wonderwords") == "2.2.0"
def vocab(file):
    return sorted(set(wonderwords.random_word._get_words_from_text_file(file+"list.txt")))
adj, nouns = vocab("adjective"), vocab("noun")
r = random.Random(128)
words = [" "+r.choice(adj)+"-"+r.choice(nouns) for _ in range(30000)]
enc = tok.encode_batch(words,add_special_tokens=False)
print(len(adj),len(nouns),len(adj)*len(nouns),"possible combinations")
print("sampled",len(words),"unique",len(set(words)),"tokens",sorted(Counter(len(e.ids) for e in enc).items()),"mean",np.mean([len(e.ids) for e in enc]))


div = base.parent / "138_mone_diversity"
p = np.load(div / "p.npz")
a, b = p["blind"], p["blind_query"]
print("same contexts and targets",np.array_equal(a[:,:1024], b[:,:1024]), np.array_equal(a[:,-1],b[:,-1]))
for split in (a,b):
    print(tok.decode(split[0,1024:].tolist()))
for group in ("wide","narrow"):
    print(group,"new values",len(set(p[group][:,-1])-set(p["train"][:,-1])))
    with (div/"scores.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["name"].startswith(group)]
    for panel in ("blind","blind_query"):
        sub=[r for r in rows if r['split']==panel]
        print(group,panel, {m: sum(int(r[m]) for r in sub) for m in ("hits","wins","both","quartet")})
for panel in ("blind","blind_query"):
    errors = Counter()
    old = set(p["train"][:,-1])
    new = set(p["wide"][:,-1]) - old
    for seed in (617,717,817):
        result = json.loads((div/f"wide-{seed}.json").read_text())["scores"][panel]
        gold = result["target"]
        assert gold == p[panel][:,-1].tolist()
        for i, ans in enumerate(result["pred"]):
            if ans == gold[i]:
                errors["correct"] += 1
            elif ans == gold[i^1]:
                errors["other supplied"] += 1
            elif ans in old:
                errors["original vocabulary"] += 1
            elif ans in new:
                errors["expansion vocabulary"] += 1
            else:
                errors["other"] += 1
    assert sum(errors.values()) == 384
    print(panel,errors)
