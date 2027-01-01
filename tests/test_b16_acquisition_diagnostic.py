from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

import scripts.modal_b16_acquisition_diagnostic as worker
import scripts.modal_babilong_eos_parity as parity
from evaluation.storage import atomic_json, file_sha256
from test_acquisition32 import fixture


def test_actual_cpu_four_paths_and_missing_generation_with_logit_traces():
    torch.set_num_threads(1)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        parent, source, _, tokenizer = fixture(root)
        backend = Tokenizer(WordLevel({'<eos>':0, '<unk>':1, 'amber':2, 'anchor':3, 'Answer':4}, unk_token='<unk>'))
        backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token='<eos>', unk_token='<unk>')
        tokenizer.save_pretrained(parent)
        metadata = json.loads((parent / 'training_metadata.json').read_text())
        metadata['progress']['step'] = 16
        for f in parent.iterdir():
            if f.name != 'training_metadata.json':
                metadata['files'][f.name] = file_sha256(f)
        atomic_json(parent / 'training_metadata.json', metadata)
        digest = file_sha256(parent / 'training_metadata.json')
        rows = list(map(json.loads, (source / 'train.jsonl').read_text().splitlines()))[:32]
        for row in rows:
            ids = tokenizer.encode(row['prompt'], add_special_tokens=False)
            targets = tokenizer.encode(' ' + row['answer'], add_special_tokens=False) + [tokenizer.eos_token_id]
            row.update(prompt_input_ids=ids, input_ids=ids+targets, labels=[-100]*len(ids)+targets)
        data = root / 'diagnostic-data'
        data.mkdir()
        (data / 'rows.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        atomic_json(data / 'saved-generation.json', {r['example_id']: {} for r in rows[:24]})
        atomic_json(data / 'manifest.json', {'checkpoint_metadata_sha256': digest,
            'checkpoint_weights_sha256': metadata['files']['model.safetensors'],
            'selection': 'CPU fixture only', 'files': {n: file_sha256(data / n)
            for n in ['rows.jsonl', 'saved-generation.json']}})
        output = root / 'output'
        output.mkdir()
        with chdir(root), patch.object(worker, 'begin', return_value=(SimpleNamespace(name='cpu-b16'), output)), \
                patch.object(worker, 'initial_checkpoint_source', return_value=parent), \
                patch.object(worker, 'finish'), patch.object(parity, 'artifacts', MagicMock()):
            result = worker.evaluate.local({}, str(parent), digest, str(data), file_sha256(data / 'manifest.json'), 'cpu')
        assert result['complete'] and result['parent_unchanged']
        assert result['comparisons']['comparisons'] == 96
        assert result['normal_generation_reused'] == 24
        assert result['normal_generation_new'] == 8
        records = json.loads((output / 'parity/records.json').read_text())
        assert len(records) == 128
        assert {r['mode'] for r in records} == {'train-b4', 'eval-b1', 'eval-b4', 'cached-gold-b1'}
        for record in records:
            assert record['finite'] and len(record['target_ranks']) == 2
            path = output / 'parity' / record['logits_path']
            assert file_sha256(path) == record['logits_sha256']
            logits = torch.load(path, weights_only=True)
            assert logits.argmax(-1).tolist() == record['predicted_token_ids']
        assert len(list((output / 'normal-generation/memory_traces/episodes').glob('*.json.gz'))) == 8
        with pytest.raises(ValueError, match='manifest changed'):
            worker.load_cohort(data, 'wrong', tokenizer)
