import test_babilong_adaptation_runner as support
import scripts.modal_ruler_initialization as worker


class RulerInitializationTests(support.BabilongWorkerTests):
    def test_fresh_memory_keeps_qwen_and_runs_actual_training_and_audits(self):
        self.run_worker(worker, 1920, 256, True, False, True, 1, initialization='fresh')

    def test_inherited_memory_resets_optimizer_and_runs_identical_audits(self):
        self.run_worker(worker, 1920, 256, True, False, True, 1, initialization='inherited')

    def test_near_acquisition_resets_optimizer_and_audits_far_transfer(self):
        self.run_worker(worker, 1920, 128, True, False, True, 1,
                        initialization='inherited', acquisition='near')

    def test_seven_digit_inherited_stage_trains_and_runs_complete_audits(self):
        self.run_worker(worker, 1920, 256, True, False, True, 7,
                        initialization='inherited', acquisition='seven')

    def test_near_seven_digit_runs_actual_training_and120_audit_generations(self):
        self.run_worker(worker, 256, 128, True, False, True, 7,
                        initialization='inherited', acquisition='near-seven')
