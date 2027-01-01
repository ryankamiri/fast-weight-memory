from contextlib import chdir
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import torch
from data.legacy.varied_retrieval import render, VariedRetrievalConfig
from evaluation.storage import file_sha256
from scripts import modal_word_transfer_control as worker
from training.checkpoint_storage import checkpoint_metadata
from training.train import load_initial_checkpoint
from test_chunk8_lr_resume import make_parent
import test_varied_early_audit


class WordTransferTests(unittest.TestCase):
    def test_actual_cpu_worker_selects_preserves_tokens_and_exports96_traces(self):
        torch.set_num_threads(1)
        test_varied_early_audit.EarlyAuditTests.setUpClass()
        tokenizer = test_varied_early_audit.EarlyAuditTests.tokenizer
        config = VariedRetrievalConfig(kv_window=128, max_sequence_tokens=1024)
        rows = []
        for family in range(8):
            for variant in range(2):
                rows.append(render(tokenizer, config, f'family{family}', f'KEY{family}',
                    f'value{chr(97 + family)}{chr(97 + variant)}', '', 'The road continued. ' * 16, 0, 0,
                    {'split': 'train', 'variant': f'assignment{variant}', 'answer_kind': 'words',
                     'value_exposure': 'training', 'template_exposure': 'familiar', 'answerable': True,
                     'requested_gap_tokens': 192, 'filler_source': 'fixture', 'requested_prefix_tokens': 0}))
        predictions = {r['example_id']: {'example_id': r['example_id'], 'hypothesis': r['answer']} for r in rows}
        cohorts, selection = worker.build_cohorts(tokenizer, rows, predictions)
        self.assertEqual([len(x) for x in cohorts.values()], [16, 16, 16])
        self.assertEqual(selection['selection'][0]['source_family'], 'family0')
        for original, remap, filler in zip(*cohorts.values()):
            self.assertNotEqual(original['answer'], remap['answer'])
            self.assertEqual(original['answer'], filler['answer'])
            worker.validate_intervention(original, remap, True)
            worker.validate_intervention(original, filler, False)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cfg, parent = make_parent(root, 2, len(tokenizer), tokenizer.eos_token_id)
            model = load_initial_checkpoint(cfg, parent)
            with torch.no_grad():
                model.lm_head.weight.zero_()
            model.save_pretrained(parent)
            tokenizer.save_pretrained(parent)
            metadata = json.loads((parent / 'training_metadata.json').read_text())
            metadata['files'].update({p.name: file_sha256(p) for p in parent.iterdir()
                                      if p.name != 'training_metadata.json'})
            (parent / 'training_metadata.json').write_text(json.dumps(metadata))
            immutable = parent.parent / 'step2'; parent.rename(immutable)
            train_path, pred_path = root / 'train.jsonl', root / 'predictions.jsonl'
            train_path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            pred_path.write_text(''.join(json.dumps(r)+'\n' for r in predictions.values()))
            request = {'name': 'cpu-word-transfer', 'dataset_sha256': 'a'*64,
                       'source_sha256': 'b'*64, 'suite': 'varied-answer-eos', 'hours': .5, 'attempts': 1}
            with chdir(root), patch.object(worker, 'prepare_workspace'), \
                 patch.object(worker, 'artifacts', MagicMock()), patch.object(worker, 'executions', MagicMock()), \
                 patch.object(worker.modal, 'current_function_call_id', return_value='cpu'):
                result = worker.audit_transfer.local(request, str(immutable.relative_to(root)),
                    file_sha256(immutable / 'training_metadata.json'), str(train_path), file_sha256(train_path),
                    str(pred_path), file_sha256(pred_path), 'cpu')
            self.assertTrue(result['complete'])
            self.assertEqual(len(result['conditions']), 6)
            output = root / 'output/cpu-word-transfer'
            self.assertEqual(len(list(output.glob('*/*/memory_traces/episodes/*.gz'))), 96)
            for condition in result['conditions'].values():
                self.assertEqual(condition['accuracy']['strata']['all']['total'], 16)
