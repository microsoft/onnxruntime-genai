# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""PyTorch BF16 reference for the Muse Glimmer 1.5 text path, KLD metrics and weight fake-quantization.

The reference is the Hugging Face implementation (transformers muse_glimmer) in BF16. Logits are computed the way the
ONNX package should ideally compute them: the BF16 final-norm hidden state is unembedded in FP32, then scaled by
output_multiplier and soft-capped (cap * tanh(x / cap)) in FP32.

Fake quantization replaces linear weights in place with their dequantized MatMulNBits encoding (or the official QAD
INT4 codes), so precision sweeps run on the reference model without exporting ONNX.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from quant_utils import fake_quant
from safetensors import safe_open

MODEL = Path("/data/models/Muse-Glimmer-1.5-30B")
QAD_INT4 = Path("/data/models/Muse-Glimmer-1.5-30B-INT4")
EOS_IDS = (200001, 200008)  # <|end_of_text|>, <|eot|>
EOM = 200007

# Linear groups of a decoder layer (HF module suffix -> group name used by recipes).
LAYER_LINEARS = {
    "self_attn.q_proj": "attn_qkv",
    "self_attn.k_proj": "attn_qkv",
    "self_attn.v_proj": "attn_qkv",
    "self_attn.gate_proj": "attn_gate",
    "self_attn.o_proj": "attn_o",
    "mlp.gate_proj": "mlp_up",
    "mlp.up_proj": "mlp_up",
    "mlp.down_proj": "mlp_down",
}


def chat_ids(tok, prompt: str, effort: str = "high", system: str | None = None) -> list[int]:
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    ids = tok.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True, reasoning_effort=effort, current_date="2026-12-19"
    )
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    return list(ids)


class GlimmerRef:
    def __init__(self, model_dir: Path = MODEL, device: str = "cuda:0", attn: str = "sdpa"):
        # Needs a transformers build with Muse Glimmer.
        from transformers.models.muse_glimmer import modeling_muse_glimmer  # noqa: PLC0415

        self.device = torch.device(device)
        self.model = modeling_muse_glimmer.MuseGlimmerForConditionalGeneration.from_pretrained(
            str(model_dir), dtype=torch.bfloat16, device_map=device, attn_implementation=attn
        )
        self.model.eval()
        self.text = self.model.model.language_model
        self.cfg = self.model.config.text_config
        self.lm_head = self.model.lm_head.weight
        self._saved: dict[str, torch.Tensor] = {}

    # ---- forward ---------------------------------------------------------------------------------

    @torch.no_grad()
    def hidden(self, ids) -> torch.Tensor:
        """Final-norm BF16 hidden states [T, H] of one sequence (no cache)."""
        x = torch.as_tensor(ids, dtype=torch.long, device=self.device).reshape(1, -1)
        return self.text(input_ids=x, use_cache=False).last_hidden_state[0]

    def head(self, h: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
        """FP32 unembedding of BF16 hidden rows, output multiplier and tanh soft cap."""
        w = self.lm_head if w is None else w
        cap = float(self.cfg.final_logit_softcapping)
        logits = (h.float() @ w.float().t()) * float(self.cfg.output_multiplier)
        return cap * torch.tanh(logits / cap)

    @torch.no_grad()
    def logits(self, ids, rows: slice | None = None, chunk: int = 2048) -> torch.Tensor:
        h = self.hidden(ids)
        if rows is not None:
            h = h[rows]
        w = self.lm_head.float()
        out = torch.empty(h.shape[0], w.shape[0], dtype=torch.float32, device=self.device)
        cap = float(self.cfg.final_logit_softcapping)
        for s in range(0, h.shape[0], chunk):
            x = (h[s : s + chunk].float() @ w.t()) * float(self.cfg.output_multiplier)
            out[s : s + chunk] = cap * torch.tanh(x / cap)
        return out

    @torch.no_grad()
    def generate(self, ids, max_new_tokens: int) -> list[int]:
        x = torch.as_tensor(ids, dtype=torch.long, device=self.device).reshape(1, -1)
        out = self.model.generate(x, max_new_tokens=max_new_tokens, do_sample=False, eos_token_id=list(EOS_IDS))
        return out[0, x.shape[1] :].tolist()

    # ---- fake quantization -----------------------------------------------------------------------

    def linears(self):
        """(name, module) of every quantizable text linear, plus ('lm_head', lm_head module)."""
        for i, layer in enumerate(self.text.layers):
            for suffix in LAYER_LINEARS:
                mod = layer.get_submodule(suffix)
                yield f"layers.{i}.{suffix}", mod
        yield "lm_head", self.model.lm_head

    def set_weights(self, plan: dict[str, int | str], block: int = 32, qad: QadCodes | None = None):
        """Restore every linear, then fake-quantize the ones named in plan: bits (4/8/16) or 'qad'."""

        self.restore()
        for name, mod in self.linears():
            mode = plan.get(name, 16)
            if mode == 16:
                continue
            self._saved[name] = mod.weight.data.clone()
            if mode == "qad":
                mod.weight.data.copy_(qad.dequant(name).to(mod.weight.device))
            else:
                mod.weight.data.copy_(fake_quant(mod.weight.data, int(mode), block))

    def restore(self):
        mods = dict(self.linears())
        for name, w in self._saved.items():
            mods[name].weight.data.copy_(w)
        self._saved.clear()


class QadCodes:
    """Official quantization-aware-trained INT4 codes (gs 256, fp16 scale and fractional fp16 offset)."""

    def __init__(self, path: Path = QAD_INT4):
        self.path = path
        index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        self.files = {}
        self.index = index
        self._open = {}
        self.safe_open = safe_open

    def _get(self, key: str) -> torch.Tensor:
        f = self.index[key]
        if f not in self._open:
            self._open[f] = self.safe_open(str(self.path / f), framework="pt")
        return self._open[f].get_tensor(key)

    @staticmethod
    def hf_prefix(name: str) -> str:
        return "lm_head" if name == "lm_head" else f"model.language_model.{name}"

    def codes(self, name: str):
        p = self.hf_prefix(name)
        return self._get(f"{p}.weight_packed"), self._get(f"{p}.weight_scale"), self._get(f"{p}.weight_offset")

    def dequant(self, name: str, device="cuda") -> torch.Tensor:
        packed, scale, offset = (t.to(device) for t in self.codes(name))
        n = packed.shape[0]
        q = torch.stack([packed & 0x0F, packed >> 4], -1).reshape(n, -1)
        k = q.shape[1]
        w = (q.float().view(n, k // 256, 256) + offset.float()[..., None]) * scale.float()[..., None]
        return w.view(n, k).to(torch.bfloat16)


# ---- metrics ---------------------------------------------------------------------------------------


@torch.no_grad()
def compute_kld(logits_ref: torch.Tensor, logits_q: torch.Tensor, chunk: int = 2048) -> dict:
    """Forward KL(P_ref || P_q) per row and top-1 agreement (row chunks keep the vocab-sized temporaries small).

    Runs on logits_q's device: a (pinned) CPU reference is copied over one chunk at a time."""
    klds, same = [], []
    for s in range(0, logits_ref.shape[0], chunk):
        q = logits_q[s : s + chunk].float()
        r = logits_ref[s : s + chunk].to(q.device, non_blocking=q.is_cuda).float()
        p_log = F.log_softmax(r, dim=-1)
        q_log = F.log_softmax(q, dim=-1)
        klds.append((p_log.exp() * (p_log - q_log)).sum(-1))
        same.append((r.argmax(-1) == q.argmax(-1)).float())
    kld = torch.cat(klds)
    top1 = torch.cat(same)
    return {
        "mean_kld": float(kld.mean()),
        "median_kld": float(kld.median()),
        "p99_kld": float(kld.quantile(0.99)),
        "max_kld": float(kld.max()),
        "top1_match": float(top1.mean()),
        "num_tokens": int(kld.numel()),
    }


def layer_index(name: str) -> int | None:
    m = re.match(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None
