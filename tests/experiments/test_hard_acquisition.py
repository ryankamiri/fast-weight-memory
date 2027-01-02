import json
from contextlib import ExitStack, chdir
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import scripts.modal_hard_acquisition as worker
from evaluation.storage import file_sha256
from tests.experiments.cpu_workers import run_training_cli_on_cpu
from test_acquisition32 import fixture
from training.checkpoint_storage import checkpoint_metadata, copy_checkpoint


def test_midpoint_policy():
    assert not worker.should_continue(9)
    assert worker.should_continue(10)
    assert worker.should_continue(15)
    assert not worker.should_continue(16)


@pytest.mark.parametrize('extend', [False, True])
def test_actual_epoch_repeats_resume_probes_and_dependent_audit(extend):
    torch.set_num_threads(1)
    with TemporaryDirectory() as directory, ExitStack() as stack:
        root = Path(directory)
        parent, data, _, tokenizer = fixture(root)
        digest = file_sha256(parent / 'training_metadata.json')
        weights = file_sha256(parent / 'model.safetensors')
        records = {s: list(map(json.loads, (data / f'{s}.jsonl').read_text().splitlines()))[:n]
                   for s,n in [('train',16),('val',32)]}
        manifest = json.loads((data / 'manifest.json').read_text())
        manifest['tokenizer_backend'] = json.loads(tokenizer.backend_tokenizer.to_str())
        for split, rows in records.items():
            for i,row in enumerate(rows):
                row['metadata'].update(family_id=f'{split}-family-{i//4}', condition='late512')
                row['group_id'] = f'{split}-family-{i//4}'
            path = data / f'{split}.jsonl'
            path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            manifest['files'][split] = {'rows':len(rows), 'sha256':file_sha256(path)}
        (data / 'manifest.json').write_text(json.dumps(manifest))
        records['audit_val'] = records['val']
        def prepare(source, digest, output, *args, **kwargs):
            import shutil
            shutil.copytree(data, output, dirs_exist_ok=True)
            return records
        output = root / 'out'
        output.mkdir()
        stack.enter_context(chdir(root))
        stack.enter_context(patch.object(worker, 'begin', return_value=(SimpleNamespace(name='hard-cpu', source_sha256='cpu'),output)))
        stack.enter_context(patch.object(worker, 'initial_checkpoint_source', return_value=parent))
        stack.enter_context(patch.object(worker.AutoTokenizer, 'from_pretrained', return_value=tokenizer))
        stack.enter_context(patch.object(worker, 'prepare_data', side_effect=prepare))
        stack.enter_context(patch.object(worker, 'train_until_deadline', side_effect=partial(run_training_cli_on_cpu,tokenizer)))
        stack.enter_context(patch.object(worker, 'should_continue', return_value=extend))
        stack.enter_context(patch.object(worker, 'copy_checkpoint', side_effect=lambda a,b,**kw:copy_checkpoint(a,b)))
        stack.enter_context(patch.object(worker.artifacts, 'commit'))
        stack.enter_context(patch.object(worker, 'finish'))
        audit = stack.enter_context(patch.object(worker, 'audit', return_value={'complete':True}))
        result = worker.run.local({},str(parent),digest,str(data),'fixture','cpu')
        assert result['complete'] and result['parent_unchanged']
        assert result['final_step'] == (32 if extend else 16)
        assert result['candidates'][-1]['progress']['examples_seen'] == 4*result['final_step']
        assert result['candidates'][-1]['progress']['epoch'] >= (7 if extend else 3)
        assert all(c['scores']['train']['n']==16 and c['scores']['val']['n']==32 for c in result['candidates'])
        assert file_sha256(parent/'model.safetensors') == weights
        assert checkpoint_metadata(result['checkpoint'])['progress']['step'] == result['selected_step']
        assert audit.call_args.args[0] == Path(result['checkpoint'])
        assert audit.call_args.args[1]['validation'] == records['audit_val']
