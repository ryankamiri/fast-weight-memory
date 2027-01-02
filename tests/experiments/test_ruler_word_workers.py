"""Variable-answer-length CPU integration for both matched word acquisition arms."""
import unittest
import test_ruler_limited_inventory_worker as fixture

class WordWorkerTests(unittest.TestCase):
    def test_fresh_words128_updates_and168_traced_generations(self):
        fixture.InventoryWorkerTests().run_worker(words=True,native=True)

    def test_limited_words128_updates104_traces_and_no_numeric_control(self):
        fixture.InventoryWorkerTests().run_worker(words=True)

    def test_matched_fresh_word_control64_traces_and_immutable_source(self):
        fixture.InventoryWorkerTests().run_worker(words=True,native=True,control_audit=True)
