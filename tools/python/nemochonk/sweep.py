# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Precision sensitivity sweep in the PyTorch reference: fake-quantize weight groups with the package's exact
MatMulNBits encoding and report KLD against the saved BF16 reference logits (kld.py make-ref).

  python sweep.py --ref <kld_ref_dir> --configs gdp_proj=4 attn_proj=4,dense_ffn=4 ... --out results.jsonl
A config is "name" or comma-separated group=bits pairs; "baseline" (no quantization) and "mxfp8" (the official
serving path's MXFP8 weights and activations) are special names.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from pytorch_ref import NemoChonkRef, compute_kld
from safetensors.torch import load_file

MODEL = Path(os.environ.get("NEMOCHONK_MODEL", "NemoChonk-Nano-95B-A7B-Preview"))

RECIPES = {
    "int4mix": "gdp_proj=4,gdp_out=4,attn_proj=4,dense_ffn=4,shared=8,lm_head=8",
    "int8all": "gdp_proj=8,gdp_out=8,gdp_gate=8,attn_proj=8,indexer=8,dense_ffn=8,shared=8,latent=8,lm_head=8",
    "int4all": "gdp_proj=4,gdp_out=4,attn_proj=4,dense_ffn=4,shared=4,latent=4,lm_head=4",
}


def parse(cfg: str) -> tuple[dict, bool]:
    if cfg == "baseline":
        return {}, False
    if cfg == "mxfp8":
        return {}, True
    cfg = RECIPES.get(cfg, cfg)
    return {k: int(v) for k, v in (kv.split("=") for kv in cfg.split(","))}, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", type=Path, required=True)
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    corpus = json.loads((args.ref / "corpus.json").read_text())
    refs = {name: load_file(str(args.ref / f"{name}.safetensors"))["logits"] for name in corpus}
    for cfg in args.configs:
        quant, mxfp8 = parse(cfg)
        t0 = time.time()
        model = NemoChonkRef(MODEL, device="cuda:0", quant=quant, mxfp8=mxfp8, verbose=False)
        kl = {}
        for name, ids in corpus.items():
            logits = model.forward(torch.tensor(ids))
            kl[name] = compute_kld(refs[name].to(logits.device), logits)
            del logits
        n = sum(v["num_tokens"] for v in kl.values())
        row = {
            "config": cfg,
            "quant": quant,
            "mxfp8": mxfp8,
            "mean_kld": sum(v["mean_kld"] * v["num_tokens"] for v in kl.values()) / n,
            "top1_match": sum(v["top1_match"] * v["num_tokens"] for v in kl.values()) / n,
            "max_kld": max(v["max_kld"] for v in kl.values()),
            "per_seq": {k: round(v["mean_kld"], 6) for k, v in kl.items()},
            "seconds": round(time.time() - t0, 1),
        }
        print(json.dumps(row), flush=True)
        with args.out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
