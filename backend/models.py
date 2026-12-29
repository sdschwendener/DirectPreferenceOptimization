"""Architecture-specific loading and text LoRA placement."""

import hashlib
import json
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from peft import PeftConfig, PeftModel
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedConfig,
    PreTrainedTokenizerFast,
)
from transformers.models.auto.tokenization_auto import get_tokenizer_config


@dataclass(frozen=True)
class Architecture:
    loader: type
    targets: str
    chat: dict = field(default_factory=dict)


def attention(names, prefix=r"model\.layers"):
    return Architecture(
        AutoModelForCausalLM, prefix + r"\.\d+\.self_attn\.(" + names + ")"
    )


standard = attention("q_proj|v_proj")
latent = attention("q_proj|q_a_proj|kv_a_proj_with_mqa")
qwen = r"\.layers\.\d+\.(self_attn\.(q_proj|v_proj)|linear_attn\.in_proj_qkv)"
ARCHITECTURES = {
    "llama": standard,
    "phi": standard,
    "phi3": attention("qkv_proj"),
    "gemma": standard,
    "gemma2": standard,
    "gemma3_text": standard,
    "mistral": standard,
    "mixtral": standard,
    "qwen2": standard,
    "kimi_k2": latent,
    "kimi_linear": attention("q_proj|v_proj|q_a_proj|kv_a_proj_with_mqa"),
    "deepseek_v2": latent,
    "deepseek_v3": latent,
    "qwen3_5": Architecture(
        AutoModelForImageTextToText,
        r"model\.language_model" + qwen,
        {"enable_thinking": False},
    ),
    "qwen3_5_text": Architecture(
        AutoModelForCausalLM, "model" + qwen, {"enable_thinking": False}
    ),
    "gemma3": Architecture(
        AutoModelForImageTextToText,
        r"model\.language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)",
    ),
}


def files_digest(root, patterns):
    files = sorted(
        {f for pattern in patterns for f in Path(root).glob(pattern) if f.is_file()}
    )
    hashed = hashlib.sha256()
    for path in files:
        with path.open("rb") as fp:
            hashed.update(
                json.dumps(
                    [path.name, hashlib.file_digest(fp, "sha256").hexdigest()]
                ).encode()
            )
    return hashed.hexdigest()


def adapter_digest(directory):
    return files_digest(
        directory, ["adapter*.json", "*.safetensors", "adapter_model.bin"]
    )


class Checkpoint:
    def __init__(self, model, revision=None, trust=False, inspect_only=False):
        self.local = Path(model).is_dir()
        self.name = str(Path(model).resolve()) if self.local else model
        if (
            trust
            and not self.local
            and not re.fullmatch(r"[0-9a-fA-F]{40}", revision or "")
        ):
            raise ValueError(
                "--trust-remote-code requires a local checkpoint or pinned Hub SHA"
            )
        if not self.local:
            cached = hf_hub_download(self.name, "config.json", revision=revision)
            revision = Path(cached).parent.name
        self.trust = trust
        try:
            self.config = AutoConfig.from_pretrained(
                self.name, revision=revision, trust_remote_code=self.trust
            )
        except ValueError:
            if not inspect_only:
                raise
            raw, _ = PreTrainedConfig.get_config_dict(self.name, revision=revision)
            self.config = PreTrainedConfig(**raw)
            self.config.model_type = raw.get("model_type", "unknown")
        self.revision = revision
        self.profile = ARCHITECTURES.get(self.config.model_type)

    def require_profile(self):
        if self.profile is None:
            raise ValueError(
                f"no training profile for model_type {self.config.model_type}"
            )
        if getattr(self.config, "quantization_config", None):
            raise ValueError("use an unquantized Safetensors checkpoint")
        return self.profile

    def weight_memory(self):
        profile = self.require_profile()
        with torch.device("meta"):
            model = profile.loader.from_config(
                self.config, trust_remote_code=self.trust
            )
        count = sum(p.numel() for p in model.parameters())
        return {
            "parameters": count,
            "bf16_bytes": 2 * count,
            "nf4_min_bytes": (count + 1) // 2,
        }

    def tokenizer(self):
        saved = get_tokenizer_config(self.name, revision=self.revision)
        # AutoTokenizer substitutes the architecture default for some checkpoints,
        # including Qwen3.5. An explicitly saved generic tokenizer already defines
        # its full tokenization pipeline in tokenizer.json.
        if not saved.get("auto_map") and saved.get("tokenizer_class") in (
            "TokenizersBackend",
            "PreTrainedTokenizerFast",
        ):
            tok = PreTrainedTokenizerFast.from_pretrained(
                self.name, revision=self.revision
            )
        else:
            tok = AutoTokenizer.from_pretrained(
                self.name, revision=self.revision, trust_remote_code=self.trust
            )
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        return tok

    def load(self, device, nf4=False, master=False):
        """Load the checkpoint. With `master`, keep float32 weights on CUDA too, so
        optimizer steps smaller than BF16 resolution are not rounded away."""
        profile = self.require_profile()
        cuda = device == "cuda"
        if cuda and (
            not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
        ):
            raise ValueError("CUDA requires BF16-capable hardware and CUDA PyTorch")
        extra = {}
        if self.config.model_type == "qwen3_5":
            # Some 5.5 checkpoints serialized vision tensors under the language
            # backbone. Match only that obsolete prefix; keep strict weight checks.
            extra["key_mapping"] = {
                r"^model\.language_model\.visual\.": "model.visual."
            }
        if nf4:
            extra["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16 if cuda else torch.float32,
                llm_int8_skip_modules=[
                    "lm_head",
                    "visual",
                    "vision_tower",
                    "multi_modal_projector",
                ],
            )
            extra["device_map"] = {"": device}
        model, info = profile.loader.from_pretrained(
            self.name,
            revision=self.revision,
            config=self.config,
            trust_remote_code=self.trust,
            use_safetensors=True,
            dtype=torch.bfloat16 if cuda and not master else torch.float32,
            output_loading_info=True,
            **extra,
        )
        for issue in ("missing_keys", "mismatched_keys", "error_msgs"):
            if info.get(issue):
                raise ValueError(f"checkpoint failed {issue} validation: {info[issue]}")
        if nf4 and not cuda:
            # bnb 0.49.2 packs CPU weights in-place on the first eval forward.
            # Small projections can violate its block shape, and DPO alternates
            # reference inference with training. Preserve the generic NF4 layout.
            from bitsandbytes.nn import Linear4bit

            for module in model.modules():
                if isinstance(module, Linear4bit):
                    module.support_avx512bf16_for_cpu = False
        return model

    def identity(self):
        return {
            "model": self.name,
            "revision": self.revision,
            "model_type": self.config.model_type,
            "local_digest": files_digest(
                self.name,
                [
                    "*.safetensors",
                    "*.json",
                    "*.model",
                    "*.jinja",
                    "chat_templates/*.jinja",
                    "*.txt",
                    "*.tiktoken",
                    "*.py",
                ],
            )
            if self.local
            else None,
        }

    def attach(self, model, directory, trainable=False):
        config = PeftConfig.from_pretrained(directory, local_files_only=True)
        base = config.base_model_name_or_path
        recorded = Path(directory) / "base_identity.json"
        same_local_weights = False
        if self.local and recorded.is_file():
            expected = json.loads(recorded.read_text()).get("local_digest")
            if expected:
                if expected != self.identity()["local_digest"]:
                    raise ValueError(
                        "adapter base fingerprint differs from selected weights or tokenizer"
                    )
                same_local_weights = True
        if (
            not same_local_weights
            and base != self.name
            and not (self.local and base and Path(base).resolve() == Path(self.name))
        ):
            raise ValueError(f"adapter expects base {base!r}, selected {self.name!r}")
        if config.revision and self.revision and config.revision != self.revision:
            raise ValueError("adapter base revision differs from selected checkpoint")
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="Found missing adapter keys")
            return PeftModel.from_pretrained(
                model, directory, is_trainable=trainable, local_files_only=True
            )
