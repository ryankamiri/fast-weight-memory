import unittest

import torch

from architectures.taal.qwen.causal_lm import TaalQwen3ForCausalLM
from evaluation.shared.batched_generation import capture_equal_length_generation
from tests.archives import require_archive

require_archive("evaluation")

from evaluation.legacy.taal.batched_controls import capture_controls, fork_memory_control
from tests.taal_fixtures import assert_session_state_equal, tiny_config


class BatchedControlsTests(unittest.TestCase):
    def test_partial_chunk_identity_and_recipient_KV(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)
        model = TaalQwen3ForCausalLM(tiny_config(
            memory_chunk_size=8, max_persistent_kv_tokens=0)).eval()
        rows = [dict(group_id='family',answer=str(i),prompt_input_ids=[2,3+i,7,8,9,10,11],
                     metadata={'query_start_token':4}) for i in range(4)]
        with torch.inference_mode():
            prefix = model.prefill(torch.tensor([r['prompt_input_ids'][:4] for r in rows]),execution_block_size=4)
            own = fork_memory_control(prefix.state, list(range(4)))
            assert_session_state_equal(own,prefix.state)
            donor = fork_memory_control(prefix.state,[1,2,3,0])
            for a,b in zip(donor.past_key_values.layers,prefix.state.past_key_values.layers):
                torch.testing.assert_close(a.keys,b.keys)
                self.assertNotEqual(a.keys.data_ptr(),b.keys.data_ptr())
            for layer,state in donor.memory_states.items():
                for name,value in state.weights.items():
                    torch.testing.assert_close(value,prefix.state.memory_states[layer].weights[name][[1,2,3,0]])
            normal = capture_equal_length_generation(model,[r['prompt_input_ids'] for r in rows],2,execution_block_size=4)
            controls = dict(capture_controls(model,rows,2,4))
            self.assertEqual(normal.token_ids,controls['normal'].token_ids)
            for a,b in zip(normal.recorders,controls['normal'].recorders):
                self.assertEqual(len(a.reads),len(b.reads))
                self.assertEqual(len(a.writes),len(b.writes))
                self.assertEqual(len(a.internal_prefixes),len(b.internal_prefixes))
            off = capture_equal_length_generation(model,[r['prompt_input_ids'] for r in rows],2,
                execution_block_size=4,memory_read_scale=0.)
            self.assertEqual(off.token_ids,controls['whole_off'].token_ids)
