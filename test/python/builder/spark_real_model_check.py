# -------------------------------------------------------------------------
# Copyright (c) Microsoft Corporation.  All rights reserved.
# Licensed under the MIT License.  See License.txt in the project root for
# license information.
# --------------------------------------------------------------------------
"""Real-model parity check for the Spark2_5 builder (manual, pre-PR evidence).

Usage (local checkpoint dir with weights + remote code + tokenizer files):
  python test/python/builder/spark_real_model_check.py \
      --model /tmp/spark-check/ckpt-x2.6-1.7b --precision int4 --ref-venv /tmp/spark-ref-venv
--model also accepts an HF repo name (builder -m; set HF_ENDPOINT if needed).

Requires builder deps in the current env plus a separate venv with
transformers==4.57.1 (remote code targets 4.x) at --ref-venv.
Export uses hf_remote=true (custom AutoConfig), hf_token=false (public repos),
and windowed_kv_cache=false: the default CPU window-sized KV caches need
runtime compaction plumbing that a plain concat-feed ORT harness cannot drive;
GQA local_window_size masking stays active either way. fp16+cpu falls back to
MultiHeadAttention (base.py is_gqa_supported). Reference outputs are cached
per model under /tmp/spark-check (precision-independent).
"""

# /// script
# requires-python = ">=3.10"
# ///
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from jinja2 import Template
from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[3]
CHECK_DIR = Path("/tmp/spark-check")
PROMPTS = [
    "What is the capital of France? Answer in one word.",
    "Write a python function that reverses a string.",
    "Translate to Chinese: The weather is nice today.",
    "What is 17 * 23? Show your reasoning briefly.",
]
NEW_TOKENS = 24
# fp16/fp32 must match all prompts exactly. int4 early divergence (before this
# token index) is only a WARNING: the accepted X2.6-1.7B int4 result flips a
# close-margin prompt at token 0 from RTN decoder-body quantization noise, not
# a builder graph bug (fp32 on the same graph is exact; see results.md).
EARLY_DIVERGENCE = 8

REF_CODE = """
import json, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
model, n = sys.argv[1], int(sys.argv[2])
m = AutoModelForCausalLM.from_pretrained(model, trust_remote_code=True, dtype=torch.float32)
t = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
out = []
for p in json.loads(sys.argv[3]):
    msgs = [{"role": "user", "content": p}]
    ids = t.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False, return_tensors="pt")
    g = m.generate(ids, max_new_tokens=n, do_sample=False, pad_token_id=t.eos_token_id,
                   output_scores=True, return_dict_in_generate=True)
    out.append({"prompt_ids": ids[0].tolist(),
                "tokens": g.sequences[0, ids.shape[1]:].tolist(),
                "first_logits": g.scores[0][0].float().tolist()})
print(json.dumps(out))
"""


def _raise_exception(msg):
    raise ValueError(msg)


def build(model, precision, out):
    source_flag = "-i" if Path(model).is_dir() else "-m"
    subprocess.run(
        [
            sys.executable,
            str(REPO / "src" / "python" / "py" / "models" / "builder.py"),
            source_flag,
            model,
            "-o",
            str(out),
            "-p",
            precision,
            "-e",
            "cpu",
            "--extra_options",
            "hf_remote=true",
            "hf_token=false",
            "windowed_kv_cache=false",
            "block_size=32",
        ],
        check=True,
        cwd=str(REPO),
    )


def gen_ref(ref_python, model, prompts, n):
    cache = CHECK_DIR / f"ref-{model.split('/')[-1]}.json"
    if cache.exists():
        print(f"reference: reusing cache {cache}")
        return json.loads(cache.read_text())
    r = subprocess.run(
        [ref_python, "-c", REF_CODE, model, str(n), json.dumps(prompts)],
        capture_output=True,
        text=True,
        check=True,
        env=os.environ.copy(),
    )
    ref = json.loads(r.stdout.strip().splitlines()[-1])
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(ref))
    return ref


def kl_div(ref_logits, ort_logits):
    """KL(ref || ort) of the first generated-token distribution (fp64 softmax)."""

    def log_softmax(x):
        x = np.asarray(x, dtype=np.float64)
        return x - x.max() - np.log(np.exp(x - x.max()).sum())

    lp, lq = log_softmax(ref_logits), log_softmax(ort_logits)
    p = np.exp(lp)
    return float((p * (lp - lq)).sum())


def gen_ort(out, model, prompts, n):
    tok = Tokenizer.from_file(str(out / "tokenizer.json"))
    onnx_files = list(out.glob("*.onnx"))
    assert len(onnx_files) == 1, f"expected one onnx file, got {onnx_files}"
    sess = ort.InferenceSession(str(onnx_files[0]), providers=["CPUExecutionProvider"])
    genai_config = json.loads((out / "genai_config.json").read_text())
    cfg = genai_config["model"]["decoder"]
    nl = cfg["num_hidden_layers"]

    inputs = {i.name: i for i in sess.get_inputs()}
    outputs = {o.name: o for o in sess.get_outputs()}
    assert {"input_ids", "attention_mask", "position_ids", "logits"} <= (inputs.keys() | outputs.keys())
    kv_dtype = {"tensor(float)": np.float32, "tensor(float16)": np.float16}[inputs["past_key_values.0.key"].type]
    # Session KV shapes are symbolic; concrete geometry comes from genai_config.
    nkv, d = cfg["num_key_value_heads"], cfg["head_size"]
    for i in range(nl):
        for kind in ("key", "value"):
            assert f"past_key_values.{i}.{kind}" in inputs
            # Graph outputs are present.N.key/value (base.py make_cache_names).
            assert f"present.{i}.{kind}" in outputs
    # eos_token_id is written at the model level, not under decoder (base.py make_genai_config).
    eos = genai_config["model"].get("eos_token_id", 1)
    eos = eos[0] if isinstance(eos, list) else eos

    # The builder does not export chat_template.jinja; render the checkpoint's
    # template (tokenizer_config.json) with the same kwargs as the reference.
    tc_path = Path(model) / "tokenizer_config.json"
    if not tc_path.is_file():
        tc_path = Path(hf_hub_download(model, "tokenizer_config.json"))
    tc = json.loads(tc_path.read_text())
    tmpl = Template(tc["chat_template"])
    tmpl.globals["raise_exception"] = _raise_exception

    results = []
    for p in prompts:
        text = tmpl.render(
            messages=[{"role": "user", "content": p}], add_generation_prompt=True, enable_thinking=False, tools=None
        )
        ids = tok.encode(text).ids
        past, offset, gen, first_logits = None, 0, [], None
        for _ in range(n):
            step_ids = ids if past is None else [gen[-1]]
            total = offset + len(step_ids)
            feeds = {
                "input_ids": np.array([step_ids], dtype=np.int64),
                "position_ids": np.arange(offset, total, dtype=np.int64)[None],
                "attention_mask": np.ones((1, total), dtype=np.int64),
            }
            for i in range(nl):
                for kind in ("key", "value"):
                    feeds[f"past_key_values.{i}.{kind}"] = (
                        past[i][kind] if past else np.zeros((1, nkv, 0, d), dtype=kv_dtype)
                    )
            res = dict(zip(outputs.keys(), sess.run(None, feeds), strict=True))
            logits = res["logits"].astype(np.float32)
            if first_logits is None:
                first_logits = logits[0, -1].tolist()
            nxt = int(logits[0, -1].argmax())
            gen.append(nxt)
            past = [{"key": res[f"present.{i}.key"], "value": res[f"present.{i}.value"]} for i in range(nl)]
            offset = total
            if nxt == eos:
                break
        results.append({"prompt_ids": ids, "tokens": gen, "first_logits": first_logits})
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--precision", default="int4", choices=["int4", "fp16", "fp32"])
    ap.add_argument("--ref-venv", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-build", action="store_true", help="reuse an existing export dir")
    ap.add_argument("--refresh-ref", action="store_true", help="ignore cached reference outputs")
    args = ap.parse_args()
    name = Path(args.model).name
    out = Path(args.out or CHECK_DIR / f"{name}-{args.precision}")
    if args.skip_build:
        assert (out / "genai_config.json").exists(), f"no existing export in {out}"
    else:
        build(args.model, args.precision, out)
    if args.refresh_ref:
        (CHECK_DIR / f"ref-{name}.json").unlink(missing_ok=True)
    ref = gen_ref(str(Path(args.ref_venv) / "bin" / "python"), args.model, PROMPTS, NEW_TOKENS)
    got = gen_ort(out, args.model, PROMPTS, NEW_TOKENS)

    rows, exact = [], 0
    for i, (a, b) in enumerate(zip(ref, got, strict=True)):
        assert a["prompt_ids"] == b["prompt_ids"], f"prompt {i}: chat-template/tokenizer mismatch"
        ra, rb = a["tokens"], b["tokens"]
        match = ra == rb
        exact += match
        first = next((j for j in range(min(len(ra), len(rb))) if ra[j] != rb[j]), min(len(ra), len(rb)))
        kl = kl_div(a["first_logits"], b["first_logits"])
        rl, ol = np.asarray(a["first_logits"]), np.asarray(b["first_logits"])
        rows.append(
            {
                "prompt": i,
                "match": match,
                "first_divergence": None if match else first,
                "kl_first_step": kl,
                "ref_tokens": ra,
                "ort_tokens": rb,
                "ref_top5": [[int(t), round(float(rl[t]), 4)] for t in np.argsort(rl)[-5:][::-1]],
                "ort_top5": [[int(t), round(float(ol[t]), 4)] for t in np.argsort(ol)[-5:][::-1]],
                "logit_max_abs_diff": float(np.abs(rl - ol).max()),
            }
        )
        print(f"  prompt {i}: {'MATCH' if match else f'diverges at token {first}'}  KL(ref||ort)={kl:.4g}")
    print(f"{args.model} {args.precision}: exact greedy match {exact}/{len(PROMPTS)}")
    print(
        f"| {name} | {args.precision} | {exact}/{len(PROMPTS)} | "
        + ", ".join("-" if r["match"] else f"p{r['prompt']}@{r['first_divergence']}" for r in rows)
        + " | "
        + ", ".join(f"{r['kl_first_step']:.3g}" for r in rows)
        + " |"
    )

    result = {"model": args.model, "precision": args.precision, "exact": exact, "prompts": rows}
    (out / "parity-result.json").write_text(json.dumps(result, indent=1))
    if args.precision in ("fp16", "fp32"):
        assert exact == len(PROMPTS), "fp16/fp32 greedy parity must be exact on all prompts"
    else:
        early = [
            (r["prompt"], r["first_divergence"])
            for r in rows
            if not r["match"] and r["first_divergence"] < EARLY_DIVERGENCE
        ]
        if early:
            print(
                f"WARNING: int4 diverged before token {EARLY_DIVERGENCE} (prompt@token {early}). "
                "Accepted cause on X2.6-1.7B: RTN quantization noise in the decoder body "
                "(fp32 on the identical graph matches exactly), not a builder bug. "
                "See /tmp/spark-check/results.md and discriminator-result.json."
            )


if __name__ == "__main__":
    main()
