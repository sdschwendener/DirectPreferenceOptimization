"""Canonical DPO token sequences shared by training and evaluation."""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from datasets import Dataset


def digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def messages(value, answer=False):
    if isinstance(value, str):
        value = [{"role": "assistant" if answer else "user", "content": value}]
    if not isinstance(value, list) or not value:
        raise ValueError("expected text or a nonempty message list")
    for msg in value:
        if (
            not isinstance(msg, dict)
            or msg.get("role") not in ("system", "user", "assistant")
            or not isinstance(msg.get("content"), str)
            or not msg["content"].strip()
        ):
            raise ValueError("invalid text message")
    if answer and (len(value) != 1 or value[0]["role"] != "assistant"):
        raise ValueError("each continuation must contain one assistant message")
    if not answer and value[-1]["role"] != "user":
        raise ValueError("the shared prompt must end with a user message")
    return value


def encode(row, tok, profile, raw, limit):
    prompt = row["prompt"]
    if raw:
        texts = [prompt, row["chosen"], row["rejected"]]
        if not all(isinstance(v, str) and v.strip() for v in texts):
            raise ValueError("raw mode requires three nonblank strings")
        # A tokenizer can append EOS automatically. Keep that terminator on answers
        # only, while preserving the tokenizer's leading special tokens.
        prompt_encoding = tok(prompt, return_special_tokens_mask=True)
        prefix = list(prompt_encoding.input_ids)
        if prompt_encoding.special_tokens_mask[-1:] == [1] and prefix[-1:] == [
            tok.eos_token_id
        ]:
            prefix.pop()
        answers = texts[1:]
        sequences = []
        for answer in answers:
            seq = list(tok(prompt + answer).input_ids)
            if seq[-2:] == [tok.eos_token_id, tok.eos_token_id] and answer.endswith(
                tok.eos_token
            ):
                seq.pop()
            if seq[-1:] != [tok.eos_token_id]:
                seq.append(tok.eos_token_id)
            sequences.append(seq)
    else:
        if not tok.chat_template:
            raise ValueError("tokenizer requires a chat template or --raw")
        context = messages(prompt)

        def render(history, generation=False):
            return tok.apply_chat_template(
                history,
                tokenize=True,
                return_dict=True,
                add_generation_prompt=generation,
                **profile.chat,
            )["input_ids"]

        prefix = render(context, True)
        completions = [messages(row[key], True) for key in ("chosen", "rejected")]
        sequences = [render(context + completion) for completion in completions]
        answers = [completion[0]["content"] for completion in completions]
    for seq in sequences:
        if not prefix or seq[: len(prefix)] != prefix:
            raise ValueError("prompt is not a token prefix of both completions")
        if len(seq) <= len(prefix) or len(seq) > limit:
            raise ValueError(
                f"empty completion or {len(seq)} tokens exceed configured limit {limit}"
            )
    chosen, rejected = (seq[len(prefix) :] for seq in sequences)
    if chosen == rejected:
        raise ValueError("chosen and rejected tokenize identically")
    prompt_id = digest(prefix)
    return {
        "original": row,
        "prompt_ids": prefix,
        "chosen_ids": chosen,
        "rejected_ids": rejected,
        "prompt_id": prompt_id,
        "pair_id": digest([prefix, chosen, rejected]),
        "group_id": str(row.get("group_id", prompt_id)),
        "source": str(row.get("source", "unspecified")),
        "chosen": answers[0],
        "rejected": answers[1],
        "prompt": prompt,
    }


@dataclass
class Preferences:
    rows: list
    report: dict

    def fingerprint(self):
        hashed = hashlib.sha256()
        for row in self.rows:
            hashed.update(bytes.fromhex(digest(row)))
        return hashed.hexdigest()

    def dataset(self):
        return Dataset.from_list(
            [
                {key: r[key] for key in ("prompt_ids", "chosen_ids", "rejected_ids")}
                for r in self.rows
            ]
        )


def load(path, tok, profile, raw, limit, inspect=False):
    ordered, errors, rows, lengths = Counter(), [], [], []
    if not tok.eos_token:
        raise ValueError("tokenizer requires EOS")
    with Path(path).open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = encode(json.loads(line), tok, profile, raw, limit)
                ordered[
                    (
                        row["prompt_id"],
                        digest(row["chosen_ids"]),
                        digest(row["rejected_ids"]),
                    )
                ] += 1
                lengths.extend(
                    len(row["prompt_ids"]) + len(row[k])
                    for k in ("chosen_ids", "rejected_ids")
                )
                rows.append(row)
            except (TypeError, KeyError, ValueError) as error:
                if not inspect:
                    raise ValueError(f"{path}:{number}: {error}") from error
                errors.append({"line": number, "error": str(error)})
    if not rows and not inspect:
        raise ValueError(f"{path}: no usable pairs")
    report = {
        "valid": len(rows),
        "invalid": errors,
        "duplicate_rows": sum(n - 1 for n in ordered.values()),
        "conflicting_pairs": sum(
            1 for p, c, r in ordered if c < r and (p, r, c) in ordered
        ),
        "length_percentiles": dict(
            zip(
                ("p50", "p95", "max"), map(float, np.percentile(lengths, [50, 95, 100]))
            )
        )
        if lengths
        else {},
    }
    return Preferences(rows, report)


def overlap(train, evaluation):
    return {
        key: len({r[key] for r in train.rows} & {r[key] for r in evaluation.rows})
        for key in ("prompt_id", "group_id")
    }


def split_rows(prefs, fraction, seed):
    """Keep connected prompts and source groups together even with multiple annotations."""
    import random

    parent = {}

    def find(key):
        parent.setdefault(key, key)
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for row in prefs.rows:
        parent[find(("prompt", row["prompt_id"]))] = find(("group", row["group_id"]))
    groups = {}
    for row in prefs.rows:
        groups.setdefault(find(("group", row["group_id"])), []).append(row)
    if len(groups) < 2:
        raise ValueError(
            "a disjoint split requires at least two independent prompt groups"
        )
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    target = round(len(prefs.rows) * fraction)
    count = 0
    held = set()
    for key in keys[:-1]:
        if held and count >= target:
            break
        held.add(key)
        count += len(groups[key])
    train, evaluation = [], []
    for row in prefs.rows:
        subset = evaluation if find(("group", row["group_id"])) in held else train
        subset.append(row["original"])
    return train, evaluation
