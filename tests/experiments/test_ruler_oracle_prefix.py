"""Token-exact prefix construction and honest suffix denominators."""
import unittest

from scripts.ruler_oracle_prefix import examples_for_prefix, suffix_scores, select_rows


class Digits:
    eos_token_id = 99
    def encode(self, text, add_special_tokens=False):
        return [50 if char == ' ' else int(char)+10 for char in text]
    def decode(self, ids):
        return ''.join(' ' if token == 50 else str(token-10) for token in ids)


class OraclePrefixTests(unittest.TestCase):
    def test_prefix_zero_is_original_and_other_prefixes_are_exact(self):
        row = {'example_id': 'a', 'answer': '1234567', 'prompt_input_ids': [90, 91]}
        for count in (0, 1, 3, 6):
            ex = examples_for_prefix([('evicted', row)], Digits(), count)[0]
            expected = [90, 91] + ([50]+list(range(11,11+count)) if count else [])
            self.assertEqual(list(ex.prompt.token_ids), expected)
            self.assertEqual(ex.references, ('1234567'[count:],))
            self.assertEqual(row['prompt_input_ids'], [90,91])

    def test_suffix_only_and_unprovided_positions_are_scored(self):
        ex = examples_for_prefix([('visible', {'example_id':'a','answer':'1234567','prompt_input_ids':[90]})], Digits(), 6)
        def result(text):
            return suffix_scores({'a':{'hypothesis':text,'stop_reason':'eos'}},ex)[0]
        self.assertTrue(result('7')['suffix_exact'])
        self.assertFalse(result('1234567')['suffix_exact'])
        self.assertFalse(result('7 extra')['suffix_exact'])
        self.assertEqual(result('7')['remaining_position_matches'],[{'digit_position':7,'correct':True}])
        self.assertEqual(result('7')['supplied_prefix_positions_not_scored'],6)

    def test_selection_uses_complete_actual_value_span(self):
        rows=[]
        for i in range(12):
            digits=list(range(11,18));ids=([90]*150+digits if i<4 else digits+[90]*150)
            rows.append({'example_id':str(i),'answer':'1234567','prompt_input_ids':ids})
        chosen=select_rows(rows,Digits())
        self.assertEqual([kind for kind,row in chosen],['visible']*4+['evicted']*8)
        with self.assertRaises(ValueError):select_rows(rows[:4],Digits())
