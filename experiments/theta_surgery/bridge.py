"""Bridge between FailureIsAllYouNeed's NumPy Breakout Policy and Weight Space Labs' Theta."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import InferenceClient
from safetensors.numpy import load_file as load_np_safetensors
from safetensors.numpy import save_file as save_np_safetensors
from torch.func import functional_call

REPO_ROOT = Path(__file__).resolve().parents[2]
VENDOR_DIR = REPO_ROOT / "vendor"
if str(VENDOR_DIR) not in sys.path:
    sys.path.insert(0, str(VENDOR_DIR))

from theta import WeightSpacePipeline  # noqa: E402
from theta.lape import LAYER_PROMPT, layer_string  # noqa: E402
from theta.windowing import Window, to_state_dict  # noqa: E402
from weight_space_breakout.policy import Policy  # noqa: E402


DEFAULT_DESCRIPTION = (
    "A small 3-layer tanh multilayer perceptron policy for 10x10 grid Breakout. "
    "It takes a 500-dimensional flattened grid observation and outputs 5 action logits "
    "(noop, noop, noop, move paddle left, move paddle right) to track and catch the ball."
)


class BreakoutPolicyNet(nn.Module):
    """Exact PyTorch nn.Module mirror of FailureIsAllYouNeed's 500 -> 32 -> 32 -> 5 tanh MLP.

    Uses standard PyTorch Linear weight orientation (out_features, in_features) so Theta's
    row-wise tokenizer groups each neuron's incoming weights together just like the
    50,000 PyTorch checkpoints Theta was pretrained on.
    """

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(500, 32)
        self.fc2 = nn.Linear(32, 32)
        self.fc3 = nn.Linear(32, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = torch.tanh(self.fc1(x))
        h2 = torch.tanh(self.fc2(h1))
        return self.fc3(h2)


def numpy_policy_to_torch(policy: Policy) -> BreakoutPolicyNet:
    net = BreakoutPolicyNet()
    w = policy.weights
    with torch.no_grad():
        net.fc1.weight.copy_(torch.from_numpy(w["W1"].T.copy()))
        net.fc1.bias.copy_(torch.from_numpy(w["b1"].copy()))
        net.fc2.weight.copy_(torch.from_numpy(w["W2"].T.copy()))
        net.fc2.bias.copy_(torch.from_numpy(w["b2"].copy()))
        net.fc3.weight.copy_(torch.from_numpy(w["W3"].T.copy()))
        net.fc3.bias.copy_(torch.from_numpy(w["b3"].copy()))
    return net.eval()


def torch_state_to_numpy_weights(
    state_dict: dict[str, torch.Tensor], clip: float = 100.0
) -> dict[str, np.ndarray]:
    def to_np(t: torch.Tensor, transpose: bool = False) -> np.ndarray:
        arr = t.detach().cpu().float().numpy()
        if transpose:
            arr = arr.T
        if clip is not None:
            arr = np.clip(arr, -clip, clip)
        return arr.astype(np.float32, copy=True)

    return {
        "W1": to_np(state_dict["fc1.weight"], transpose=True),
        "b1": to_np(state_dict["fc1.bias"]),
        "W2": to_np(state_dict["fc2.weight"], transpose=True),
        "b2": to_np(state_dict["fc2.bias"]),
        "W3": to_np(state_dict["fc3.weight"], transpose=True),
        "b3": to_np(state_dict["fc3.bias"]),
    }


def torch_state_to_numpy_policy(
    state_dict: dict[str, torch.Tensor], clip: float = 100.0
) -> Policy:
    return Policy(torch_state_to_numpy_weights(state_dict, clip=clip))


def load_fiayn_checkpoint(path: Path) -> Policy:
    return Policy(load_np_safetensors(str(path)))


def save_fiayn_checkpoint(policy: Policy, path: Path) -> None:
    save_np_safetensors(policy.weights, str(path))


def get_or_create_signals(
    model: nn.Module,
    cache_path: Path,
    description_text: str = DEFAULT_DESCRIPTION,
) -> dict[str, Any]:
    """Fetch authentic Qwen3-Embedding-8B LAPE and description vectors once, then cache locally."""
    if cache_path.is_file():
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN is required to generate custom Qwen3-Embedding-8B LAPE vectors."
        )

    client = InferenceClient(
        model="Qwen/Qwen3-Embedding-8B",
        provider="auto",
        api_key=token,
    )
    layer_strings = {
        key: layer_string(key, tuple(value.shape))
        for key, value in model.state_dict().items()
        if value.is_floating_point() and value.numel()
    }
    all_prompts = [LAYER_PROMPT + text for text in layer_strings.values()] + [
        description_text
    ]

    all_arr = None
    last_err = None
    for attempt in range(5):
        try:
            all_arr = client.feature_extraction(all_prompts, normalize=False)
            break
        except Exception as err:
            last_err = err
            time.sleep(2 ** attempt)
    if all_arr is None:
        raise RuntimeError(f"Failed to fetch Qwen3-Embedding-8B vectors: {last_err}")

    lape = {
        key: torch.from_numpy(np.asarray(vec, dtype=np.float32))
        for key, vec in zip(layer_strings.keys(), all_arr[:-1], strict=True)
    }
    description = torch.from_numpy(np.asarray(all_arr[-1], dtype=np.float32))

    payload = {
        "lape": lape,
        "description": description,
        "layer_strings": layer_strings,
        "description_text": description_text,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)
    return payload


class ThetaLatentEditor:
    """Differentiable weight-space editor powered by a frozen Theta checkpoint.

    Implements unpadded single-window tokenization and trust-region residual decoding:
        W(z) = W_base + residual_scale * (Decode(z) - Decode(z_base))
    so optimization starts identically at W_base while every update moves along Theta's
    learned weight-space manifold.
    """

    def __init__(
        self,
        pipeline: WeightSpacePipeline,
        reference_model: nn.Module,
        lape: dict[str, torch.Tensor],
        description: torch.Tensor | None = None,
        device: str = "cpu",
    ) -> None:
        self.pipeline = pipeline.to(device)
        self.pipeline.model.eval()
        self.pipeline.model.requires_grad_(False)
        self.device = torch.device(device)
        self.lape = lape
        self.description = description

        self.ref_state_cpu = {
            k: v.detach().cpu().clone() for k, v in reference_model.state_dict().items()
        }
        full_window = self.pipeline.prepare_state(
            self.ref_state_cpu, lape=self.lape, description=self.description
        )[0]
        self.n_tokens = int(full_window.mask.any(dim=-1).sum().item())
        self.window = Window(
            tokens=full_window.tokens[: self.n_tokens],
            mask=full_window.mask[: self.n_tokens],
            pos=full_window.pos[: self.n_tokens],
            signals={
                name: value[: self.n_tokens]
                for name, value in full_window.signals.items()
            },
        )
        self.positions = self.window.pos[None].to(self.device)
        self.signals = {
            name: value[None].to(self.device)
            for name, value in self.window.signals.items()
        }
        self.layer_keys = [
            k for k, v in self.ref_state_cpu.items() if v.is_floating_point() and v.numel()
        ]
        self.token_layer_ids = self.window.pos[:, 0].long()

    @torch.no_grad()
    def encode(self, model: nn.Module) -> torch.Tensor:
        sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        w = self.pipeline.prepare_state(sd, lape=self.lape, description=self.description)[0]
        tokens = w.tokens[: self.n_tokens]
        pos = w.pos[: self.n_tokens]
        sigs = {k: v[: self.n_tokens] for k, v in w.signals.items()}
        z = self.pipeline.model.encode([tokens], [pos], signals=[sigs])[0]
        return z.to(self.device)

    def decode_tokens(self, z: torch.Tensor) -> torch.Tensor:
        return self.pipeline.model.decode(z[None], self.positions, signals=self.signals)[0]

    def tokens_to_state_dict(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        weights = to_state_dict(
            [Window(tokens.cpu(), self.window.mask, self.window.pos)],
            self.ref_state_cpu,
            self.pipeline.tokenizer,
        )
        return {k: v.to(self.device) for k, v in weights.items()}

    def decode_state_dict(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.tokens_to_state_dict(self.decode_tokens(z))

    def make_residual_forward(
        self,
        model: BreakoutPolicyNet,
        z0: torch.Tensor,
        use_shell: bool = False,
        editable_keys: set[str] | None = None,
        residual_scale: float = 1.0,
    ):
        radius = z0.shape[-1] ** 0.5

        def project_shell(z: torch.Tensor) -> torch.Tensor:
            return radius * F.normalize(z, dim=-1)

        z_init = project_shell(z0) if use_shell else z0.clone()
        z_param = nn.Parameter(z_init.detach().clone())

        w0 = {k: v.detach().to(self.device).clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            d0 = self.decode_state_dict(z_init)

        def current_weights() -> dict[str, torch.Tensor]:
            z_eff = project_shell(z_param) if use_shell else z_param
            dec = self.decode_state_dict(z_eff)
            out = {}
            for k in w0:
                if editable_keys is None or k in editable_keys:
                    out[k] = w0[k] + residual_scale * (dec[k] - d0[k])
                else:
                    out[k] = w0[k]
            return out

        def forward(x: torch.Tensor) -> torch.Tensor:
            return functional_call(model, current_weights(), (x,))

        return z_param, current_weights, forward, project_shell
