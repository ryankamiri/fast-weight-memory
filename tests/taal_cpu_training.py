"""Exercise the real training CLI on CPU without a CUDA or W&B service."""
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch
import torch

def run_training_cli_on_cpu(tokenizer, recipe, name, output, deadline, attempt, initial_checkpoint=None, probe_policy='recipe', stop_after_step=None):
    import training.train as cli
    from training.checkpoint_storage import resume_checkpoint
    cuda = types.SimpleNamespace(is_available=lambda: True, set_device=lambda _:None,
        is_bf16_supported=lambda:True, get_device_name=lambda _:'CPU')
    class CpuTorch:
        def __getattr__(self,key):
            if key=='cuda':return cuda
            if key=='device':return lambda *a,**k:torch.device('cpu')
            return getattr(torch,key)
    args=['training.train','--config',str(recipe),'--resume',str(resume_checkpoint(Path('checkpoints')/name) or initial_checkpoint),'--checkpoint-retention','rolling']
    if stop_after_step:args+=['--stop-after-step',str(stop_after_step)]
    fake=MagicMock();fake.id=name
    with patch.object(cli,'torch',CpuTorch()),patch.object(cli.AutoTokenizer,'from_pretrained',return_value=tokenizer),patch.object(cli.wandb,'init',return_value=MagicMock(__enter__=lambda _:fake,__exit__=lambda *a:False)),patch.object(sys,'argv',args),patch.dict('os.environ',{'CHECKPOINT_RUN_ID':name}),patch('training.retrieval_validation.validate',side_effect=AssertionError('Likelihood must be skipped')):
        cli.main()
    return {'returncode':0}
