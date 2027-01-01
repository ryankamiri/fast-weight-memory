"""CoNAM 259. Paired score intervention at token one, read-only study 234 weights."""
from scripts import modal_conam256 as controls
from scripts import modal_review1217 as frozen
from jaxtyping import Float, Int
from scripts.modal_conam256 import a, s, m, torch, json, time, digest, Path, modal, F, origin, patch, prev

NAME = 'conam-259-first-answer-logits'
T = controls.T.parent / '259_first_token'
ROOT = controls.ROOT.parent / NAME
app = modal.App(NAME, include_source=False)
image = controls.image
MIX = [0., .125, .25, .5, 1.]
GAINS = [1, 4, 8, 16, 32, 64]


class Reader(frozen.Neural):
    """Same neural path as study 256. Expose separate logits before combination."""
    def components(
        self, banks, question, prefix
    ) -> tuple[
        Float[torch.Tensor, "S_logits vocab_size"],
        Float[torch.Tensor, "S_logits vocab_size"],
        Float[torch.Tensor, "S_logits"],
        Float[torch.Tensor, "S_logits"],
    ]:
        q: Int[torch.Tensor, "1 S_query"] = frozen.h.tensor(self.model, [question])
        prior: Int[torch.Tensor, "1 S_prefix"] = frozen.h.tensor(self.model, [prefix]).view(1, -1).long()
        size = len(prefix) + 1
        addr: Float[torch.Tensor, "1 1 S d_m"] = self.ad.address(torch.cat([q, prior], 1), self.vocab)
        parts: list[Float[torch.Tensor, "1 S_logits H*d_m"]] = []

        def recall(
            layer,
            u: Float[torch.Tensor, "1 S D_model"],
            raw: Float[torch.Tensor, "1 S D_q"],
            w: tuple[Float[torch.Tensor, "1 H d_m d_f"], Float[torch.Tensor, "1 H d_f d_m"]],
            route: Float[torch.Tensor, "1 1 S 1"] | None,
            recipe,
        ) -> Float[torch.Tensor, "1 S H*d_m"]:
            z: Float[torch.Tensor, "1 H S d_m"] = F.normalize(
                layer.address(raw + layer.lora[0](u), 0) + 0.15 * addr, dim=-1
            )
            diff: Float[torch.Tensor, "1 H S d_m"] = a.read(z, tuple(w)) - a.read(z, self.init(layer))
            delta: Float[torch.Tensor, "1 H S d_m"] = F.rms_norm(diff, (self.d,), eps=1e-12)
            out: Float[torch.Tensor, "1 S H*d_m"] = (
                delta.transpose(1, 2) * F.silu(layer.gate(u)).unsqueeze(-1)
            ).flatten(2)
            parts.append(out[:, -size:])
            return out

        with patch.object(a, 'recall', recall):
            lm: Float[torch.Tensor, "1 S_logits vocab_size"] = a.logits(
                self.model, self.mem, self.r, (None, banks, None), q, prior, size
            )
        assert len(parts) == self.N
        x: Float[torch.Tensor, "1 S_logits H*d_m"] = torch.stack(parts).mean(0)
        aux: Float[torch.Tensor, "1 S_logits vocab_size"] = 32 * (
            F.normalize(F.linear(x, self.head), dim=-1) @ self.vocab.T
        )
        content: Float[torch.Tensor, "1 S_logits"] = F.normalize(x, dim=-1) @ self.halt[:-9]
        bias: Float[torch.Tensor, "S_logits"] = self.halt[-9:][
            torch.arange(size, device=self.dev).clamp(max=8)
        ]
        return aux[0], lm[0], content[0], bias


def mask(
    scores: Float[torch.Tensor, "*positions vocab_size"], eos
) -> Float[torch.Tensor, "*positions vocab_size"]:
    out: Float[torch.Tensor, "*positions vocab_size"] = scores.clone()
    out[..., eos] = -1e5
    if eos == 151645:
        out[..., 151643] = -1e5
    return out


def generate(net, banks, q, cap):
    direct, lm, content, bias = net.components(banks, q, [])
    direct, lm = direct[0], lm[0]
    assert torch.isfinite(direct).all() and torch.isfinite(lm).all()
    first_halt = (content + bias).item()
    variants = {}
    cache = {}
    for name, first in [('native', direct), ('combined', direct + lm)]:
        picked = int(mask(first, net.eos).argmax()) if first_halt <= 0 else net.eos
        if picked not in cache:
            ids = [picked]
            while ids[-1] != net.eos and len(ids) < cap:
                d, l, x, b = net.components(banks, q, ids)
                scores = mask(d[-1] + l[-1], net.eos)
                assert torch.isfinite(scores).all() and torch.isfinite(x+b).all()
                ids.append(net.eos if (x[-1]+b[-1]).item() > 0 else int(scores.argmax()))
            cache[picked] = ids
        variants[name] = cache[picked]
    return variants, direct, lm, first_halt


def trace(net, banks, row, cap):
    # Gold is not passed to the decoder. Score and teacher-force only afterwards.
    out, d, l, start = generate(net, banks, row['q'], cap)
    target = row['y'][0]
    assert row['y'][-1] == net.eos
    starts = [int(mask(d + ratio*l, net.eos).argmax()) for ratio in MIX]
    lm_best = int(mask(l, net.eos).argmax())
    ids = sorted(set(starts + [lm_best, target]))
    out['parts'] = {str(t): [float(d[t]), float(l[t])] for t in ids}
    out['starts'], out['lm_best'] = starts, lm_best
    out['ranks'] = [1 + int((mask(z, net.eos) > z[target]).sum()) for z in (d, l, d+l)]
    out['first_stop'] = start
    _, _, x, b = net.components(banks, row['q'], row['y'][:-1])
    assert torch.isfinite(x+b).all()
    out['content'], out['bias'] = x.tolist(), b.tolist()
    return out


@torch.no_grad()
def work(model, c, ds, ck, pilot):
    net = Reader(model, c, ck, pilot)
    assert net.r['path']=='neural' and net.r['inject']=='kv' and not net.r['width']
    assert net.r['chunk']==512 and not any(p.requires_grad for p in model.parameters())
    cap = 9 if c['bench']=='R' else 32
    panels = ds[c['bench']]
    out = []
    for i, block in enumerate(panels):
        banks = net.prefill(block['ctx'])
        revisions = [t._version for pair in banks for t in pair]
        out.append([trace(net, banks, row, cap) for row in block['rows']])
        assert revisions == [t._version for pair in banks for t in pair]
        if not i or (i+1)%10==0 or i+1==len(panels):
            print('evaluated', c['name'], i+1, '/', len(panels), flush=True)
        del banks
    assert digest(pilot)==c['pilot'] and digest(ck)==origin(c)['sha']
    return dict(contract=c, out=out, sha=c['pilot'], device=str(model.device))


def check(c):
    controls.original.check(dict(c,source=digest(controls.original.__file__),app=controls.original.NAME))
    assert c['app']==NAME and c['source']==digest(__file__) and c['reader']==digest(frozen.__file__)
    assert c['steps']==0 and c['offset']=={'R':17408,'B':2736}[c['bench']]
    assert c['fresh']==(c['bench']=='B') and c['gains']==GAINS and c['mix']==MIX
    assert c['data']==digest('/stream256.json' if Path('/stream256.json').exists() else controls.T/'panels.json')


@app.function(image=image, **dict(m.opts, gpu='A100', max_containers=2, timeout=480, retries=0, scaledown_window=5))
def run(c):
    check(c)
    start = time.monotonic()
    s.base.artifacts.reload()
    path = ROOT / c['name'] / 'result.json'
    if path.exists():
        assert json.loads(path.read_bytes())['contract']==c
        return digest(path)
    ref, par = origin(c), c['parent']
    print('loading', c['name'], c['offset'], torch.cuda.get_device_name(),flush=True)
    result = work(a.b.load(ref['origin']['origin']['recipe']), c,
                  json.loads(Path('/stream256.json').read_bytes()),
                  prev.ROOT/ref['origin']['name']/'step576.pt', ROOT.parent/par['app']/par['name']/'resume.pt')
    result.update(seconds=time.monotonic()-start, gpu=torch.cuda.get_device_name())
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,allow_nan=False))
    s.base.artifacts.commit()
    print('verified', c['name'], result['seconds'], digest(path), flush=True)
    return digest(path)


@app.local_entrypoint()
def launch():
    plan = T/'batch.json'
    assert digest(plan)==(T/'batch.tested').read_text().strip()
    jobs = json.loads(plan.read_bytes())
    assert len(jobs)==2 and {j['bench'] for j in jobs}=={'R','B'}
    for c in jobs:
        check(c)
    calls = []
    for c in jobs:
        name = c['name']
        receipt = T/(name+'.call')
        if receipt.exists():
            call = modal.FunctionCall.from_id(receipt.read_text().strip())
        else:
            call = run.spawn(c)
            receipt.write_text(call.object_id)
        calls.append((name,call))
        print('submitted', name, call.object_id, flush=True)
    volume = modal.Volume.from_name('taal-runs')
    for name, call in calls:
        sha = call.get(timeout=610)
        raw = b''.join(volume.read_file('output/'+NAME+'/'+name+'/result.json'))
        dest = T/(name+'.json')
        assert not dest.exists() or dest.read_bytes()==raw
        dest.write_bytes(raw)
        assert digest(dest)==sha
        (T/(name+'.sha256')).write_text(sha)
        print('downloaded', name, sha, flush=True)
