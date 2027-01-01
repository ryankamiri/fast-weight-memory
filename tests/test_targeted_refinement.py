from functools import partial
from taal_cpu_training import run_training_cli_on_cpu
import json
import sys
import types
from contextlib import ExitStack, chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

import pytest
import torch
from test_acquisition32 import fixture

import scripts.modal_targeted_refinement as worker
from evaluation.storage import file_sha256
from training.checkpoint_storage import checkpoint_metadata, copy_checkpoint


def test_midpoint_requires_hard_gain_and_no_easy_regression():
    rows = [{'example_id': str(i), 'answer': 'yes', 'metadata': {'condition': 'late512' if i < 2 else 'early160'}} for i in range(4)]
    predictions = [{'example_id': str(i), 'hypothesis': 'yes'} for i in range(4)]
    baseline = {'correct': 3, 'hard_correct': 1, 'easy_correct': 2}
    assert worker.midpoint_decision(predictions, rows, baseline)['continue']
    predictions[2]['hypothesis'] = 'no'
    assert not worker.midpoint_decision(predictions, rows, baseline)['continue']
    with pytest.raises(ValueError):
        worker.midpoint_decision(predictions[:-1], rows, baseline)


@pytest.mark.parametrize('continue_after_midpoint', [False, True])
def test_actual_training_pause_resume_and_generation_only(continue_after_midpoint):
    torch.set_num_threads(1)
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        root = Path(tmp)
        parent, data, _, tokenizer = fixture(root)
        stack.enter_context(chdir(tmp))
        digest = file_sha256(parent / 'training_metadata.json')
        original = file_sha256(parent / 'model.safetensors')
        records = {s: list(map(json.loads, (data / f'{s}.jsonl').read_text().splitlines()))[:n] for s,n in [('train',128),('val',32)]}
        for split, rows in records.items():
            for i, row in enumerate(rows):
                row['metadata']['condition'] = 'late512'
                row['metadata']['family_id'] = f'{split}-family-{i//4}'
                row['group_id'] = f'{split}-family-{i//4}'
        manifest = json.loads((data / 'manifest.json').read_text())
        manifest['tokenizer_backend'] = json.loads(tokenizer.backend_tokenizer.to_str())
        for split, rows in records.items():
            path = data / f'{split}.jsonl'
            path.write_text(''.join(json.dumps(r)+'\n'for r in rows))
            manifest['files'][split] = {'rows': len(rows), 'sha256': file_sha256(path)}
        (data / 'manifest.json').write_text(json.dumps(manifest))
        def prepare(source, manifest, output, tok, arm, parent_digest):
            import shutil
            shutil.copytree(data, output, dirs_exist_ok=True)
            return records
        cpu_train = partial(run_training_cli_on_cpu, tokenizer)
        stack.enter_context(patch.object(worker,'begin',return_value=(types.SimpleNamespace(name='targeted-cpu'),root/'out')))
        (root/'out').mkdir()
        stack.enter_context(patch.object(worker,'prepare_data',side_effect=prepare))
        stack.enter_context(patch.object(worker,'initial_checkpoint_source',return_value=parent))
        stack.enter_context(patch.object(worker.AutoTokenizer,'from_pretrained',return_value=tokenizer))
        stack.enter_context(patch.object(worker,'train_until_deadline',side_effect=cpu_train))
        stack.enter_context(patch.object(worker.artifacts,'commit'))
        stack.enter_context(patch.object(worker,'finish'))
        stack.enter_context(patch.object(worker,'copy_checkpoint',side_effect=lambda s,d,**kw:copy_checkpoint(s,d)))
        baseline={k:-1 if continue_after_midpoint else 33 for k in ['correct','hard_correct','easy_correct']}
        result=worker.learn.local({},str(parent),digest,str(data),'x',baseline,'cpu')
        assert result['complete']
        assert result['final_step']==(16 if continue_after_midpoint else 8)
        assert result['progress']['examples_seen']==4*result['final_step']
        assert result['parent_unchanged'] and file_sha256(parent/'model.safetensors')==original
        assert checkpoint_metadata(result['checkpoint'])['training_config']['validation']['include_likelihood_probe'] is False
