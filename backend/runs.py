"""Durable, single-process training state and atomic publication."""

import contextlib
import fcntl
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch
from peft import PeftModel
from transformers import TrainerCallback
from transformers.trainer import TRAINING_ARGS_NAME
from trl import DPOTrainer


def write_json(path, data):
    staging = path.with_name("." + path.name + "." + uuid4().hex)
    try:
        staging.write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


@contextlib.contextmanager
def publish_directory(destination):
    destination = Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent, prefix=".rust-dpo-") as tmp:
        work = Path(tmp) / "output"
        work.mkdir()
        yield work
        parent_fd = os.open(destination.parent, os.O_RDONLY)
        try:
            fcntl.flock(parent_fd, fcntl.LOCK_EX)
            if os.path.lexists(destination):
                raise FileExistsError(destination)
            work.rename(destination)
        finally:
            os.close(parent_fd)


@contextlib.contextmanager
def run_lock(run):
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"another trainer owns {run}") from error
        yield


class LogMetrics(TrainerCallback):
    def __init__(self, run):
        self.path = run / "metrics.jsonl"
        self.attempt = uuid4().hex

    def on_log(self, args, state, control, logs=None, **kwargs):
        with self.path.open("a", encoding="utf-8") as out:
            print(
                json.dumps(
                    {
                        "attempt": self.attempt,
                        "step": state.global_step,
                        "metrics": logs,
                    },
                    allow_nan=False,
                ),
                file=out,
            )


class Trainer(DPOTrainer):
    def _prepare_dataset(self, dataset, processing_class, args, dataset_name):
        # Both splits already carry the exact token IDs used by preflight and hf-eval.
        return dataset

    def _save(self, output_dir=None, state_dict=None):
        if isinstance(self.model, PeftModel):
            return super()._save(output_dir, state_dict)
        # Trainer resumes full checkpoints with load_state_dict, which expects the
        # live module names even if the input checkpoint used a converted layout.
        folder = Path(output_dir or self.args.output_dir)
        self.model.save_pretrained(
            folder, state_dict=state_dict, save_original_format=False
        )
        self.processing_class.save_pretrained(folder)
        torch.save(self.args, folder / TRAINING_ARGS_NAME)

    def _save_checkpoint(self, model, trial):
        run = Path(self.args.output_dir)
        name = f"checkpoint-{self.state.global_step}"
        with TemporaryDirectory(dir=run, prefix=".saving-") as staging:
            self.args.output_dir = staging
            try:
                super()._save_checkpoint(model, trial)
            finally:
                self.args.output_dir = str(run)
            (Path(staging) / name).rename(run / name)


def register_run(run, identity, resume):
    path = run / "manifest.json"
    if resume:
        checkpoint = Path(resume).resolve()
        if (
            checkpoint.parent != run
            or not (checkpoint / "trainer_state.json").is_file()
        ):
            raise ValueError(
                "resume requires a completed checkpoint from the selected run"
            )
        if json.loads(path.read_text()) != identity:
            raise ValueError("checkpoint and requested run identities differ")
        newer = [
            p
            for p in run.glob("checkpoint-*")
            if p.name[11:].isdigit() and int(p.name[11:]) > int(checkpoint.name[11:])
        ]
        if newer:
            raise ValueError("resume from the latest completed checkpoint in this run")
    elif path.exists():
        raise ValueError(
            f"existing run {run} requires --resume-from or a fresh --run-dir"
        )
    else:
        write_json(path, identity)
