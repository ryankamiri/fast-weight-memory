"""Train the two CoNAM specialists or verify their ordered training streams offline."""

import argparse
import json
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from data.conam.sources import STORIES, TOKENIZER, digest, manifest
from training.conam.curriculum import (
    REFERENCE,
    audit_stage,
    check_files,
    fingerprint,
    recipe,
    run_id,
    stages,
)
from training.conam.fit import GROUPS, Fit, run_stage

HOST = {
    "config.json": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
}


def load_host(model_dir: Path, device: str):
    for filename, expected in HOST.items():
        if digest(model_dir / filename) != expected:
            raise ValueError(f"Unexpected Qwen3-0.6B {filename}")
    torch.backends.cuda.matmul.allow_tf32 = False
    return Qwen3ForCausalLM.from_pretrained(
        model_dir,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation="sdpa",
        use_safetensors=True,
    ).to(device)


def tiny_host(config):
    torch.manual_seed(config["seed"])
    return Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=32,
            head_dim=8,
            intermediate_size=64,
            num_attention_heads=8,
            num_key_value_heads=4,
            num_hidden_layers=2,
            vocab_size=128,
            eos_token_id=config["eos"],
            bos_token_id=1,
        )
    )


def examples(config):
    for stage in config["stages"]:
        rows = []
        for i in range(stage["steps"]):
            token = 12 + i + stage["offset"]
            rows.append(
                {
                    "ctx": [1, 2, 3, token, 5, 6, 7, 8, 9, 10],
                    "rows": [{"q": [1, 2, 3], "y": [token, config["eos"]]}],
                }
            )
        yield stage, {"single": rows}


def verify_checkpoint(config, path: Path):
    name = config["checkpoint"]
    if digest(path) != manifest("frozen.json")["checkpoints"][name]["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}")
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (
        fingerprint(state["contract"])
        != json.loads(REFERENCE.read_text())[name]["contract"]
    ):
        raise ValueError(f"Wrong checkpoint lineage for {name}")
    # Group counters start at the decoder reset or at the point of unfreezing.
    final = config["stages"][-1]
    end = final["offset"] + final["steps"]
    starts = {stage["mode"]: stage["offset"] for stage in config["stages"]}
    expected_steps = [
        end - starts.get(mode, 0)
        for mode in ("decoder", "address", "joint", "numeric", "numeric", "numeric")
    ]
    optimizer = state["opt"]
    rates = config["rates"]
    scale = config["stages"][-1].get("scale", 1.0)
    for key, group, expected in zip(
        GROUPS, optimizer["param_groups"], expected_steps, strict=True
    ):
        if group["lr"] != rates[key] * scale:
            raise ValueError(f"Final learning rate mismatch for {key}")
        steps = {int(optimizer["state"][i]["step"]) for i in group["params"]}
        if steps != {expected}:
            raise ValueError(f"Final AdamW step mismatch for {key}")
    print(f"{name} verified checkpoint, contract and six AdamW groups")


def verify(config, root: Path, checkpoints: Path | None = None):
    name = config["checkpoint"]
    ref = json.loads(REFERENCE.read_text())[name]
    check_files(config, root)
    total = questions = step = 0
    for stage, data in stages(config, root):
        if "reset" in stage:
            step = 0
        if stage["offset"] != step:
            raise ValueError(f"Inconsistent optimizer offset for {stage['name']}")
        result = audit_stage(config, stage, data)
        if result != ref["stages"][run_id(stage)]:
            raise ValueError(f"Batch order or content mismatch at {stage['name']}")
        step += stage["steps"]
        total += stage["steps"]
        questions += result["questions"]
        print(f"Verified {stage['name']} through step {step}", flush=True)
    if checkpoints is not None:
        verify_checkpoint(config, checkpoints / f"{name}.pt")
    print(
        f"{name} verified {len(config['stages'])} stages, {total} updates, {questions} training questions"
    )


def train(config, data_root, model_dir, device, output, resume=None):
    example = config["checkpoint"] == "example"
    if not example:
        verify(config, data_root)
    if output.exists():
        raise FileExistsError(f"Use a new training directory: {output}")
    model = tiny_host(config) if example else load_host(model_dir, device)
    fit = Fit(model, config)
    if resume:
        fit.restore(resume)
        if fit.stage_index == len(config["stages"]) - 1:
            raise ValueError("The supplied checkpoint already finished this curriculum")
    output.mkdir(parents=True, exist_ok=False)
    (output / "recipe.json").write_text(json.dumps(config, indent=2) + "\n")
    stream = examples(config) if example else stages(config, data_root)
    for i, (stage, data) in enumerate(stream):
        if i <= fit.stage_index:
            continue
        run_stage(fit, stage, data)
        fit.save(output / f"{stage['name']}.pt")


def show_plan(config):
    print(f"{config['checkpoint']} | {len(config['stages'])} stages")
    total = 0
    for stage in config["stages"]:
        total += stage["steps"]
        end = stage["offset"] + stage["steps"]
        reset = " (new optimizer)" if "reset" in stage else ""
        print(
            f"{stage['name']:<43} {stage['steps']:>5} updates   AdamW {end:>5}{reset}"
        )
    print(f"{total} total updates")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("task", nargs="?", choices=("ruler", "babilong", "example"))
    source.add_argument("--config", type=Path, help="Use an explicit recipe path")
    parser.add_argument(
        "--sources",
        type=Path,
        help="Input assets for a missing dataset and the Qwen3 model",
    )
    parser.add_argument(
        "--stories",
        type=Path,
        help="BABILong data for a rebuild (default: pinned local HF snapshot)",
    )
    parser.add_argument("--data", type=Path, default=Path("datasets/conam-replay"))
    parser.add_argument(
        "--model", type=Path, help="Directory containing the original Qwen3-0.6B files"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--resume", type=Path, help="Completed stage from the same recipe"
    )
    parser.add_argument(
        "--checkpoints", type=Path, help="Also verify the original frozen checkpoint"
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--plan",
        action="store_true",
        help="List stages without loading data or weights",
    )
    action.add_argument("--verify-only", action="store_true")
    action.add_argument("--output", type=Path, help="New training directory")
    args = parser.parse_args(argv)
    recipes = Path(__file__).resolve().parents[1] / "configs" / "conam"
    cfg = recipe(args.config or recipes / f"{args.task}.yaml")
    if args.checkpoints and not args.verify_only:
        parser.error("--checkpoints requires --verify-only")
    if args.resume and not args.output:
        parser.error("--resume requires a new --output directory")
    if args.plan:
        show_plan(cfg)
        return
    if args.output and args.output.exists():
        raise FileExistsError(f"Use a new training directory: {args.output}")
    if cfg["checkpoint"] == "example":
        if args.verify_only:
            parser.error("Verification requires a frozen recipe")
    else:
        if args.stories and not args.sources:
            parser.error("--stories requires --sources")
        if args.sources and not args.model:
            args.model = (args.sources / TOKENIZER).parent
        if args.output and not args.model:
            parser.error("Specify --model or --sources for training")
        if not args.data.exists():
            if not args.sources:
                parser.error(
                    "Supply --sources to build missing data or point --data to a verified tree"
                )
            from data.conam.reproduce import reproduce

            stories = args.stories or Path.home() / ".cache/huggingface/hub" / STORIES
            reproduce(args.sources, stories, args.data)
    if args.verify_only:
        verify(cfg, args.data, args.checkpoints)
    else:
        train(cfg, args.data, args.model, args.device, args.output, args.resume)


if __name__ == "__main__":
    main()
