"""Single-process Hugging Face worker for the Rust CLI."""

import gc
import json
import math
import os
import re
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import transformers
import trl
from evaluate import evaluate, judge
from huggingface_hub import snapshot_download
from models import Checkpoint, adapter_digest, files_digest
from peft import LoraConfig, TaskType, prepare_model_for_kbit_training
from preferences import digest, load, overlap, split_rows
from runs import (
    LogMetrics,
    Trainer,
    publish_directory,
    register_run,
    run_lock,
    verify_checkpoint,
    write_json,
)
from transformers import set_seed
from trl import DPOConfig


def cache_scores(trainer, dataset, run, split, identity, batch_size):
    path = run / f"reference-{split}-{digest(identity)}.json"
    if path.exists():
        checksum, chosen, rejected = json.loads(path.read_text())
        if checksum != digest([path.name, chosen, rejected]):
            raise ValueError(f"corrupted reference scores in {path}")
    else:
        chosen, rejected = [], []
        trainer.model.eval()
        for start in range(0, len(dataset), batch_size):
            records = [
                dataset[i] for i in range(start, min(start + batch_size, len(dataset)))
            ]
            batch = trainer._prepare_inputs(trainer.data_collator(records))
            with trainer.accelerator.autocast():
                c, r = trainer.compute_ref_log_probs(batch)
            chosen.extend(c.float().tolist())
            rejected.extend(r.float().tolist())
        write_json(path, [digest([path.name, chosen, rejected]), chosen, rejected])
    return dataset.add_column("ref_chosen_logps", chosen).add_column(
        "ref_rejected_logps", rejected
    )


def train(opts, base, tok, training, validation):
    output = Path(opts["output"]).resolve()
    run = Path(opts["run_dir"] or (str(output) + ".run")).resolve()
    if output == run or output in run.parents:
        raise ValueError("run directory must be outside the final model directory")
    cuda = opts["device"] == "cuda"
    if cuda and torch.cuda.is_available():
        memory = base.weight_memory()
        # Full training keeps a float32 policy beside the BF16 reference.
        copies = 3 if opts["full"] else 2 if opts["adapter"] else 1
        minimum = copies * memory["nf4_min_bytes" if opts["nf4"] else "bf16_bytes"]
        free, _ = torch.cuda.mem_get_info()
        if minimum > free:
            raise ValueError(
                f"weights alone require at least {minimum} bytes, only {free} free on CUDA"
            )
    run_options = {
        k: v for k, v in opts.items() if k not in ("resume_from", "run_dir", "output")
    }
    ref_choice = opts["reference"] or ("initial-adapter" if opts["adapter"] else "base")
    identity = {
        "schema_version": 1,
        "options": run_options,
        "base": base.identity(),
        "reference": ref_choice,
        "template": digest([tok.chat_template, base.profile.chat]),
        "data": training.fingerprint(),
        "worker_digest": files_digest(
            Path(__file__).parent,
            ["train.py", "models.py", "preferences.py", "runs.py"],
        ),
        "eval_data": validation.fingerprint() if validation else None,
        "adapter_digest": adapter_digest(opts["adapter"]) if opts["adapter"] else None,
        "versions": {
            name: version(name)
            for name in (
                "torch",
                "trl",
                "peft",
                "transformers",
                "accelerate",
                "datasets",
                "tokenizers",
                "safetensors",
            )
            + (("bitsandbytes",) if opts["nf4"] else ())
        },
        "hardware": torch.cuda.get_device_name()
        if opts["device"] == "cuda" and torch.cuda.is_available()
        else "cpu",
    }
    with run_lock(run):
        if output.exists():
            raise FileExistsError(output)
        set_seed(opts["seed"])
        model = base.load(opts["device"], opts["nf4"], master=opts["full"])
        if opts["nf4"]:
            model = prepare_model_for_kbit_training(
                model, gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        ref = None
        config = None
        matched = [
            name
            for name, _ in model.named_modules()
            if re.fullmatch(base.profile.targets, name)
        ]
        if opts["full"]:
            ref = base.load(opts["device"]).requires_grad_(False).eval()
            # The multimodal checkpoint is used only for its language backbone.
            projector = getattr(
                getattr(model, "model", None), "multi_modal_projector", None
            )
            if projector is not None:
                projector.requires_grad_(False)
            visual = getattr(getattr(model, "model", None), "visual", None)
            if visual is not None:
                visual.requires_grad_(False)
            vision_tower = getattr(getattr(model, "model", None), "vision_tower", None)
            if vision_tower is not None:
                vision_tower.requires_grad_(False)
        elif opts["adapter"]:
            model = base.attach(model, opts["adapter"], trainable=True)
            ref = base.load(opts["device"], opts["nf4"])
            if ref_choice == "initial-adapter":
                ref = base.attach(ref, opts["adapter"])
            ref.requires_grad_(False).eval()
        else:
            layers = {int(name.split(".layers.")[1].split(".")[0]) for name in matched}
            expected = set(range(base.config.get_text_config().num_hidden_layers))
            if not matched or layers != expected:
                raise ValueError(
                    f"incomplete LoRA projection coverage; missing layers {sorted(expected - layers)}"
                )
            config = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                target_modules=base.profile.targets,
                r=opts["rank"],
                lora_alpha=opts["rank"],
                revision=base.revision,
            )
        identity["target_modules"] = (
            [n for n, m in model.named_modules() if hasattr(m, "lora_A")]
            if opts["adapter"]
            else matched
            if not opts["full"]
            else []
        )
        register_run(run, identity, opts["resume_from"])
        write_json(
            run / "data.json",
            {
                "train": training.report,
                "validation": validation.report if validation else None,
            },
        )
        args = DPOConfig(
            output_dir=str(run),
            seed=opts["seed"],
            data_seed=opts["seed"],
            num_train_epochs=opts["epochs"],
            max_steps=opts["max_steps"] or -1,
            per_device_train_batch_size=opts["batch_size"],
            per_device_eval_batch_size=opts["batch_size"],
            gradient_accumulation_steps=opts["gradient_accumulation_steps"],
            learning_rate=opts["learning_rate"],
            beta=opts["beta"],
            max_length=opts["max_length"],
            bf16=cuda,
            use_cpu=not cuda,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            save_strategy="steps",
            save_steps=opts["save_steps"],
            save_total_limit=opts["save_total_limit"],
            eval_steps=opts["eval_steps"],
            eval_strategy="steps" if validation else "no",
            metric_for_best_model="eval_loss"
            if opts["best"] or opts["patience"]
            else None,
            report_to="none",
            logging_steps=1,
            logging_nan_inf_filter=False,
        )
        trainer = Trainer(
            model=model,
            ref_model=ref,
            args=args,
            processing_class=tok,
            train_dataset=training.dataset(),
            eval_dataset=validation.dataset() if validation else None,
            peft_config=config,
            callbacks=[LogMetrics(run)],
        )
        trainer.patience = opts["patience"]
        if opts["precompute_reference"]:
            trainer.train_dataset = cache_scores(
                trainer,
                trainer.train_dataset,
                run,
                "train",
                identity,
                opts["batch_size"],
            )
            if validation:
                trainer.eval_dataset = cache_scores(
                    trainer,
                    trainer.eval_dataset,
                    run,
                    "eval",
                    identity,
                    opts["batch_size"],
                )
            trainer.precompute_ref_logps = True
            if trainer.ref_model is not None:
                # Accelerate 1.13 tracks even models prepared for evaluation only.
                # Release the reference after both splits are cached.
                trainer.accelerator._models.remove(trainer.ref_model)
            trainer.ref_model = None
            del ref
            gc.collect()
        result = trainer.train(resume_from_checkpoint=opts["resume_from"])
        if result.global_step < 1 or not math.isfinite(result.training_loss):
            raise ValueError("training did not complete a finite DPO update")
        best = trainer.state.best_global_step
        if best and best != result.global_step:
            checkpoint = run / f"checkpoint-{best}"
            verify_checkpoint(checkpoint, run)
            trainer._load_from_checkpoint(str(checkpoint))
        with publish_directory(output) as stage:
            if opts["full"]:
                # Training needed float32; the published weights stay BF16 as before.
                if cuda:
                    model.to(torch.bfloat16)
                model.save_pretrained(
                    stage, save_original_format=base.config.model_type != "qwen3_5"
                )
            else:
                trainer.accelerator.unwrap_model(trainer.model).save_pretrained(
                    stage, selected_adapters=["default"]
                )
            tok.save_pretrained(stage)
            if not opts["full"]:
                write_json(stage / "base_identity.json", identity["base"])
                if ref_choice == "initial-adapter":
                    write_json(stage / "reference.json", identity["adapter_digest"])
        write_json(
            run / "execution.json",
            {
                "schema_version": 1,
                "base": identity["base"],
                "steps": result.global_step,
                "best_step": best,
                "best_eval_loss": trainer.state.best_metric,
                "operation": "full-dpo" if opts["full"] else "lora-dpo",
                "dtype": "nf4" if opts["nf4"] else ("bf16" if cuda and not opts["full"] else "fp32"),
                "compute": "bf16" if cuda else "fp32",
                "metrics": result.metrics,
                "tokens_per_second": trainer._total_train_tokens
                / max(result.metrics["train_runtime"], 1e-9),
                "context_limit": opts["max_length"],
                "backend": identity["versions"],
                "peak_allocated": torch.cuda.max_memory_allocated() if cuda else None,
                "peak_reserved": torch.cuda.max_memory_reserved() if cuda else None,
            },
        )


def export(opts, base):
    converter = Path(opts["converter"]).resolve(strict=True)
    output = Path(opts["output"]).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as tmp:
        model = base.load("cpu")
        if opts["adapter"]:
            model = base.attach(model, opts["adapter"]).merge_and_unload(
                safe_merge=True
            )
        merged = Path(tmp) / "merged"
        model.save_pretrained(
            merged, save_original_format=base.config.model_type != "qwen3_5"
        )
        # Keep original SentencePiece, BPE and custom tokenizer assets for llama.cpp.
        patterns = [
            "tokenizer*",
            "*.model",
            "*.tiktoken",
            "vocab.*",
            "merges.txt",
            "added_tokens.json",
            "special_tokens_map.json",
            "*.jinja",
            "tekken.json",
            "*.py",
        ]
        assets = (
            Path(base.name)
            if base.local
            else Path(
                snapshot_download(
                    base.name, revision=base.revision, allow_patterns=patterns
                )
            )
        )
        for pattern in patterns:
            for asset in assets.glob(pattern):
                if asset.is_file():
                    shutil.copyfile(asset, merged / asset.name)
        del model
        gc.collect()
        gguf = Path(tmp) / "policy.gguf"
        subprocess.run(
            [
                sys.executable,
                str(converter),
                str(merged),
                "--outfile",
                str(gguf),
                "--outtype",
                opts["outtype"],
            ],
            check=True,
        )
        with gguf.open("rb") as f:
            if f.read(4) != b"GGUF":
                raise ValueError("converter output lacks GGUF header")
        os.link(gguf, output)


def dispatch(opts):
    action = opts["action"]
    if action == "hf-judge":
        return judge(opts)
    base = Checkpoint(
        opts["model"],
        opts["revision"],
        opts["trust_remote_code"],
        inspect_only=action == "hf-inspect",
    )
    if action == "hf-inspect":
        report = {
            "schema_version": 1,
            "model": base.name,
            "revision": base.revision,
            "architecture": base.config.model_type,
            "text_profile": bool(base.profile),
            "backend": {
                "transformers": transformers.__version__,
                "trl": trl.__version__,
            },
            "fixture_tested_lora": base.config.model_type
            in {
                "llama",
                "qwen3_5",
                "phi",
                "phi3",
                "gemma",
                "mistral",
                "mixtral",
                "deepseek_v3",
                "kimi_linear",
            },
            "target_modules": base.profile.targets if base.profile else None,
            "checkpoint_qualification": "unverified",
            "quantized": bool(getattr(base.config, "quantization_config", None)),
        }
        if opts["memory"]:
            report["weight_memory"] = base.weight_memory()
        if opts["run_dir"]:
            evidence = json.loads(
                (Path(opts["run_dir"]) / "execution.json").read_text()
            )
            if evidence["base"] != base.identity():
                raise ValueError(
                    "run evidence belongs to different base weights or revision"
                )
            report.update(
                checkpoint_qualification="training-completed", execution=evidence
            )
        if not opts["data"]:
            print(json.dumps(report, indent=2))
            return
    base.require_profile()
    if action == "hf-export":
        return export(opts, base)
    tok = base.tokenizer()

    def read(path):
        return load(
            path,
            tok,
            base.profile,
            opts["raw"],
            opts["max_length"],
            inspect=action == "hf-inspect",
        )

    training = read(opts["data"])
    validation = read(opts["eval_data"]) if opts.get("eval_data") else None
    collisions = overlap(training, validation) if validation else {}
    if action == "hf-inspect":
        report.update(
            data=training.report,
            validation=validation.report if validation else None,
            overlap=collisions,
        )
        if opts["show_pair"] is not None:
            i = opts["show_pair"]
            if i >= len(training.rows):
                raise ValueError("pair index exceeds valid row count")
            row = training.rows[i]
            report["pair"] = {
                k: row[k] for k in ("prompt_ids", "chosen_ids", "rejected_ids")
            }
            for side in ("chosen", "rejected"):
                report["pair"][side + "_mask"] = [0] * len(row["prompt_ids"]) + [
                    1
                ] * len(row[side + "_ids"])
        print(json.dumps(report, indent=2))
    elif action == "hf-split":
        train_rows, eval_rows = split_rows(
            training, opts["eval_fraction"], opts["seed"]
        )
        with publish_directory(opts["out"]) as stage:
            for filename, subset in (
                ("train.jsonl", train_rows),
                ("eval.jsonl", eval_rows),
            ):
                with (stage / filename).open("w", encoding="utf-8") as out:
                    for row in subset:
                        print(json.dumps(row, ensure_ascii=False), file=out)
    elif action == "hf-eval":
        evaluate(opts, base, tok, training)
    else:
        if any(collisions.values()):
            raise ValueError(f"train/eval split overlaps: {collisions}")
        train(opts, base, tok, training, validation)


def main(opts):
    try:
        dispatch(opts)
    except (
        ValueError,
        OSError,
        RuntimeError,
        UserWarning,
        subprocess.CalledProcessError,
    ) as error:
        sys.exit(f"{opts['action']}: {error}")
