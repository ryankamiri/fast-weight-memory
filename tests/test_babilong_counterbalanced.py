from test_babilong_adaptation_runner import BabilongWorkerTests
import scripts.modal_babilong_counterbalanced as worker

class CounterbalancedWorkerTests(BabilongWorkerTests):
    def test_actual_training_and120_traced_generations(self):
        self.run_worker(worker,2048,2176,True,True)

    def test_continuation_preserves_optimizer_and_uses_next128_steps(self):
        self.run_worker(worker,2176,2304,True,True)

    def test_single_event_curriculum_preserves_questions_and_eviction(self):
        self.run_worker(worker,2048,2176,True,True,history_mode='single-event')

    def test_queried_history_curriculum_with_matched_baselines(self):
        self.run_worker(worker,2176,2304,True,True,history_mode='queried-history')

    def test_final_locations_curriculum_with_matched_baselines(self):
        self.run_worker(worker,2176,2304,True,True,history_mode='final-locations')

    def test_two_person_selection_and_three_person_transfer(self):
        self.run_worker(worker,2176,2304,True,True,history_mode='two-person')

    def test_mixed_family_training_order_preserves_exposure_and_audit(self):
        self.run_worker(worker,2176,2304,True,True,history_mode='two-person',mixed_families=True)
