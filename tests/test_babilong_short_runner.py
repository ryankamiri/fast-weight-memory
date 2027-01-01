from test_babilong_adaptation_runner import BabilongWorkerTests
import scripts.modal_babilong_short_curriculum as short_worker

class BabilongShortWorkerTests(BabilongWorkerTests):
 def test_actual_training_and120_traced_generations(self):
  self.run_worker(short_worker,1920,2048,True)
