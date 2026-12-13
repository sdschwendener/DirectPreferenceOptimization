"""Durable, single-process training state and atomic publication."""

import contextlib
import fcntl
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import torch
from models import files_digest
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
    attempt_steps = 0
    attempt_pairs = 0

    def _prepare_dataset(self, dataset, processing_class, args, dataset_name):
        # Both splits already carry the exact token IDs used by preflight and hf-eval.
        return dataset

    def get_batch_samples(self, epoch_iterator, num_batches, device):
        batches, count = super().get_batch_samples(epoch_iterator, num_batches, device)
        # Trainer averages microbatch means. Give every pair equal weight even
        # when the final microbatch in an accumulation window is smaller.
        sizes = [len(batch["input_ids"]) // 2 for batch in batches]
        self.attempt_steps += bool(batches)
        self.attempt_pairs += sum(sizes)
        if len(set(sizes)) > 1:
            total = sum(sizes)
            for batch, size in zip(batches, sizes):
                batch["loss_scale"] = size * len(batches) / total
        return batches, count

    def compute_loss(self, model, inputs, **kwargs):
        scale = inputs.pop("loss_scale", None)
        loss = super().compute_loss(model, inputs, **kwargs)
        return loss if scale is None else loss * scale

    def _get_grad_norm(self, model, grad_norm=None):
        norm = super()._get_grad_norm(model, grad_norm)
        if not torch.isfinite(self._tr_loss) or not torch.isfinite(norm):
            raise ValueError("non-finite DPO loss or gradient before optimizer update")
        return norm

    def log(self, logs, start_time=None):
        # Resume and early stopping both invalidate the planned step/sample counts.
        if "train_runtime" in logs:
            duration = max(logs["train_runtime"], 1e-9)
            logs["train_steps_per_second"] = self.attempt_steps / duration
            logs["train_samples_per_second"] = self.attempt_pairs / duration
        super().log(logs, start_time)

    def _finalize_training(self, *args, **kwargs):
        # The trainer resets the sum on resume but divides by lifetime steps.
        # We log every step, and checkpoint history excludes discarded attempts.
        self._total_loss_scalar = sum(
            r["loss"] for r in self.state.log_history if "loss" in r
        )
        return super()._finalize_training(*args, **kwargs)

    def _out_of_patience(self):
        best = self.state.best_global_step
        return (
            self.patience
            and best
            and (self.state.global_step - best >= self.patience * self.state.eval_steps)
        )

    def _determine_best_metric(self, metrics, trial):
        improved = super()._determine_best_metric(metrics, trial)
        if self._out_of_patience():
            self.control.should_training_stop = True
        if improved or self.control.should_training_stop:
            self.control.should_save = True
        return improved

    def _run_epoch(self, *args, **kwargs):
        # A crash can leave a final checkpoint awaiting publication mid-epoch.
        if self.state.global_step >= self.state.max_steps or self._out_of_patience():
            self.control.should_training_stop = True
            return
        return super()._run_epoch(*args, **kwargs)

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
            checkpoint = Path(staging) / name
            if self.state.best_global_step == self.state.global_step:
                # Only persist the step. Transformers points at the temporary directory.
                self.state.best_model_checkpoint = None
                self.state.save_to_json(checkpoint / "trainer_state.json")
            write_json(checkpoint / "checksum", checkpoint_digest(checkpoint, run))
            checkpoint.rename(run / name)
        if self.args.save_total_limit:
            for old in checkpoints(run)[: -self.args.save_total_limit]:
                if (
                    old.name != f"checkpoint-{self.state.best_global_step}"
                    and (old / "checksum").is_file()
                ):
                    shutil.rmtree(old)


def checkpoints(run):
    return sorted(
        (p for p in run.glob("checkpoint-*") if p.is_dir() and p.name[11:].isdigit()),
        key=lambda p: int(p.name[11:]),
    )


def checkpoint_digest(checkpoint, run):
    return [
        checkpoint.name,
        files_digest(run, ["manifest.json"]),
        files_digest(checkpoint, ["*.*"]),
    ]


def verify_checkpoint(checkpoint, run):
    expected = json.loads((checkpoint / "checksum").read_text())
    if checkpoint_digest(checkpoint, run) != expected:
        raise ValueError("checkpoint files are missing or corrupted")


def register_run(run, identity, resume):
    path = run / "manifest.json"
    if resume:
        checkpoint = Path(resume).resolve()
        saved = checkpoints(run)
        if not saved or checkpoint != saved[-1]:
            raise ValueError("resume from the latest completed checkpoint in this run")
        if json.loads(path.read_text()) != identity:
            raise ValueError("checkpoint and requested run identities differ")
        verify_checkpoint(checkpoint, run)
    elif path.exists() or checkpoints(run):
        raise ValueError(
            f"existing run {run} requires --resume-from or a fresh --run-dir"
        )
    else:
        write_json(path, identity)
