import test_babilong_adaptation_runner as support
import scripts.modal_ruler_numeric as worker

class RulerNumericWorkerTests(support.BabilongWorkerTests):
    def test_actual_training_and120_traced_generations(self):
        self.run_worker(worker,1920,2048,True,False,True)

    def test_one_digit_stage_keeps_paired_batches_and_complete_audit(self):
        self.run_worker(worker,2048,2176,True,False,True,1)

    def test_matched_answer_style_preserves_prompts_and_runs_complete_audit(self):
        self.run_worker(worker,2048,2176,True,False,True,1,True)
