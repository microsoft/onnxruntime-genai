# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""GenAI Engine helpers for Muse Glimmer packages.

smoke:   greedy generation of one chat prompt (prints the reply)
bench:   single-request TTFT / prefill / decode tokens-per-second (forced --max-new tokens, EOS suppressed)
traces:  batched sampled replies to calibration prompts (JSONL of prompt+reply ids), for GPTQ / KV calibration
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

# An ORT GenAI build's wheel directory to import instead of the installed onnxruntime_genai package.
GENAI_WHEEL = os.environ.get("GLIMMER_GENAI_WHEEL")
EOT, EOM, EOS = 200008, 200007, 200001
ESSAY = (
    "Write a detailed technical essay about the history of numerical linear algebra, covering Gaussian "
    "elimination, LU and QR factorizations, iterative Krylov methods, and modern GPU implementations."
)
# Consecutive Engine.run() calls that may end in a request-less CAPACITY_BLOCKED or RETRYABLE event (nothing ran)
# before a helper gives up instead of spinning.
MAX_BLOCKED_RUNS = 100


def plugin_library() -> str:
    """The CUDA plugin EP library: GLIMMER_EP_LIB, else the one of the installed onnxruntime package."""
    path = os.environ.get("GLIMMER_EP_LIB")
    if path is None:
        import onnxruntime  # noqa: PLC0415

        path = str(Path(onnxruntime.__file__).parent / "capi" / "libonnxruntime_providers_cuda.so")
    if not Path(path).exists():
        raise FileNotFoundError(f"CUDA plugin EP library {path} not found; set GLIMMER_EP_LIB")
    return path


def load_genai():
    """Import ORT and GenAI and register the CUDA plugin EP. Must run before torch / transformers are imported: their
    bundled CUDA libraries clash with the plugin's (segfault or a hang in og.Model otherwise)."""
    if GENAI_WHEEL:
        sys.path.insert(0, GENAI_WHEEL)
    import onnxruntime  # noqa: F401, PLC0415  (load this build's ORT before GenAI)
    import onnxruntime_genai as og  # noqa: PLC0415

    if os.environ.get("GLIMMER_GENAI_LOG"):
        og.set_log_options(enabled=True, ansi_tags=False, warning=True, graph_capture=True)
    try:
        og.register_execution_provider_library("CUDAExecutionProvider", plugin_library())
    except Exception as exc:
        if "already" not in str(exc).lower():
            raise
    return og


def tokenizer(package: Path):
    """The tokenizer files build_package.py copies into the package."""
    from transformers import AutoTokenizer  # noqa: PLC0415 (load GenAI before transformers)

    return AutoTokenizer.from_pretrained(str(package))


def chat(tok, prompt: str | list, effort: str = "high") -> list[int]:
    msgs = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
    ids = tok.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True, reasoning_effort=effort, current_date="2026-12-19"
    )
    return list(ids["input_ids"] if hasattr(ids, "keys") else ids)


class GenAIEngine:
    def __init__(self, model_dir, overlay: dict | None = None, cuda_graph: bool | None = None):
        """overlay: config overrides (e.g. engine.dynamic_batching.max_batch_size) that hold on every device. A runtime
        profile would otherwise replace them after the overlay, so profile selection is pinned to the base config
        unless ORTGENAI_ENABLE_RUNTIME_PROFILE is set."""
        og = load_genai()
        self.og = og
        self._blocked_runs = 0
        overlay = dict(overlay or {})
        if overlay:
            os.environ.setdefault("ORTGENAI_ENABLE_RUNTIME_PROFILE", "none")
        if cuda_graph is not None:
            # GenAI syncs the CUDA provider's enable_cuda_graph to this session entry, for the decoder and the drafter.
            value = "1" if cuda_graph else "0"
            cfg = json.loads((Path(model_dir) / "genai_config.json").read_text())
            model = overlay.setdefault("model", {})
            for section in ("decoder", "dflash2"):
                if section in cfg["model"]:
                    model.setdefault(section, {}).setdefault("session_options", {})["ep.cuda.enable_cuda_graph"] = value
        t0 = time.time()
        cfg = og.Config(str(model_dir))
        if overlay:
            cfg.overlay(json.dumps(overlay))
        self.model = og.Model(cfg)
        self.engine = og.Engine(self.model)
        self.load_s = time.time() - t0

    def request_events(self, buf):
        """The request events of one Engine.run(). A request-less CAPACITY_BLOCKED or RETRYABLE event means nothing
        ran; the next run retries, up to MAX_BLOCKED_RUNS in a row. Any other request-less event raises."""
        og = self.og
        blocked = None
        for ev in self.engine.run(buf):
            if ev.request is not None:
                yield ev
            elif ev.flags & (og.EngineEventFlags.CAPACITY_BLOCKED | og.EngineEventFlags.RETRYABLE):
                blocked = ev.error_code
            else:
                raise RuntimeError(f"engine failed: flags={ev.flags}, error_code={ev.error_code}")
        self._blocked_runs = self._blocked_runs + 1 if blocked is not None else 0
        if self._blocked_runs >= MAX_BLOCKED_RUNS:
            raise RuntimeError(f"engine made no progress in {self._blocked_runs} consecutive runs: {blocked}")

    def generate(
        self, prompt_ids, max_new: int, do_sample=False, temperature=1.0, top_p=1.0, top_k=0, min_new: int = 0
    ) -> tuple[list[int], dict]:
        og = self.og
        req = self.engine.create_request()
        turn = og.TurnOptions(req)
        turn.set_do_sample(do_sample)
        if do_sample:
            turn.set_temperature(temperature)
            turn.set_top_p(top_p)
            turn.set_top_k(top_k)
        turn.set_max_generated_tokens(max_new)
        if min_new:
            turn.set_min_generated_tokens(min_new)
        buf = self.engine.create_event_buffer(16)
        out, times = [], []
        t0 = time.perf_counter()
        req.begin_turn(np.asarray(prompt_ids, dtype=np.int32), turn)
        while self.engine.has_pending_requests():
            for ev in self.request_events(buf):
                if ev.flags & og.EngineEventFlags.FAILED:
                    raise RuntimeError(f"request failed: {ev.error_code}")
                if ev.flags & og.EngineEventFlags.TOKEN:
                    out.append(int(ev.token))
                    times.append(time.perf_counter())
        req.close()
        stats = {
            "ttft_s": times[0] - t0 if times else None,
            "decode_tps": (len(out) - 1) / (times[-1] - times[0]) if len(out) > 1 else 0.0,
        }
        return out, {**stats, "times": [t - t0 for t in times]}


def smoke(args):
    tok = tokenizer(args.model)
    eng = GenAIEngine(args.model, {"engine": {"dynamic_batching": {"max_batch_size": 1}}}, args.cuda_graph)
    ids = chat(tok, args.prompt, args.effort)
    out, st = eng.generate(ids, args.max_new)
    print(
        json.dumps(
            {
                "load_s": round(eng.load_s, 1),
                "prompt": len(ids),
                "new": len(out),
                "ttft_s": round(st["ttft_s"], 3),
                "decode_tps": round(st["decode_tps"], 1),
            }
        )
    )
    print(tok.decode(out))


def bench(args):
    tok = tokenizer(args.model)
    eng = GenAIEngine(args.model, {"engine": {"dynamic_batching": {"max_batch_size": 1}}}, args.cuda_graph)
    ids = chat(tok, args.prompt, "high")
    if args.prompt_tokens > len(ids):
        corpus = json.loads(Path(args.corpus).read_text())
        filler = [t for n in ("prose", "code") for t in corpus[n][1:]]
        need = args.prompt_tokens - len(ids)
        filler = (filler * (need // len(filler) + 1))[:need]
        ids = ids[:1] + filler + ids[1:]
    eng.generate(ids[:64], 16)  # warm up; graphs are captured on later sightings of a shape
    eng.generate(ids[:64], 16)
    if args.prompt_tokens:
        eng.generate(ids, 4)  # GEMM tactics of the prefill chunk shapes are profiled on first sight
    spec0 = eng.engine.get_speculative_stats() if hasattr(eng.engine, "get_speculative_stats") else None
    out, st = eng.generate(ids, args.max_new, min_new=args.max_new)
    t = st["times"]
    windows = {}
    for lo in range(0, len(out), 512):
        hi = min(lo + 512, len(out) - 1)
        if hi - lo >= 16:
            windows[f"{lo}-{hi}"] = round((hi - lo) / (t[hi] - t[lo]), 1)
    res = {
        "prompt_tokens": len(ids),
        "new_tokens": len(out),
        "load_s": round(eng.load_s, 1),
        "ttft_s": round(st["ttft_s"], 3),
        "prefill_tps": round(len(ids) / st["ttft_s"], 1),
        "decode_tps": round(st["decode_tps"], 1),
        "decode_tps_windows": windows,
    }
    if spec0 is not None:
        spec = eng.engine.get_speculative_stats()
        rounds = spec.get("draft_forward_passes", 0) - spec0.get("draft_forward_passes", 0)
        if rounds:
            accepted = spec["draft_tokens_accepted"] - spec0["draft_tokens_accepted"]
            res["speculative"] = {
                "rounds": rounds,
                "accepted_per_round": round(accepted / rounds, 2),
                "proposed_per_round": round(
                    (spec["draft_tokens_proposed"] - spec0["draft_tokens_proposed"]) / rounds, 2
                ),
            }
    print(json.dumps(res))
    print(repr(tok.decode(out[:120])))
    if args.save:
        args.save.write_text(json.dumps({**res, "tokens": out}))


LCB_HUB = Path.home() / ".cache/huggingface/hub/datasets--livecodebench--code_generation_lite/snapshots"
GENERAL_PROMPTS = [
    "Explain how a modern CPU's branch predictor works and why it matters for performance.",
    "Write a short story about a lighthouse keeper who discovers a message in a bottle.",
    "Compare the economic policies of mercantilism and free trade, with historical examples.",
    "Derive the formula for the variance of a binomial random variable.",
    "Write a bash script that finds the ten largest files under a directory and prints their sizes.",
    "Summarize the causes and consequences of the Thirty Years' War.",
    "Explain backpropagation in neural networks with a small worked numerical example.",
    "Design a REST API for a library management system and describe its endpoints.",
    "Prove that there are infinitely many primes congruent to 3 modulo 4.",
    "Explain how a transformer language model is trained, from tokenization to the optimizer.",
]


def calibration_prompts(n: int, seed: int, lcb_prepare: Path, lcb_evaluated: Path, mmlu: Path) -> list[list[dict]]:
    """Chat message lists disjoint from the evaluations: LiveCodeBench problems dated before 2025 (the evaluated v6
    window starts 2025-01-04), MMLU-Pro questions outside the evaluated 200, and general prompts. Half code.

    lcb_prepare: directory of the LiveCodeBench harness's prepare_lcb.py (SYSTEM, build_prompt: the evaluated prompt
    format); lcb_evaluated: JSONL of the evaluated problems (question_id), which are excluded; mmlu: the MMLU-Pro
    sample JSONL whose 200 evenly spaced questions are evaluated and excluded."""

    sys.path.insert(0, str(lcb_prepare))
    from prepare_lcb import SYSTEM, build_prompt  # noqa: PLC0415

    rng = random.Random(seed)
    evaluated = {json.loads(line)["question_id"] for line in lcb_evaluated.read_text().splitlines() if line.strip()}
    pool, seen = [], set()
    for path in sorted(next(LCB_HUB.iterdir()).glob("test*.jsonl")):
        with path.open() as f:
            for line in f:
                r = json.loads(line)
                if (
                    r["contest_date"] < "2025-01-01"
                    and r["question_id"] not in evaluated
                    and r["question_id"] not in seen
                ):
                    seen.add(r["question_id"])
                    pool.append(r)
    rng.shuffle(pool)
    n_code = n // 2
    prompts = [
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_prompt(r)}] for r in pool[:n_code]
    ]
    lines = mmlu.read_text().splitlines()
    evaluated_mmlu = {(i * len(lines)) // 200 for i in range(200)}
    others = [i for i in range(len(lines)) if i not in evaluated_mmlu]
    rng.shuffle(others)
    for i in others[: max(n - n_code - len(GENERAL_PROMPTS), 0)]:
        prompts.append(json.loads(lines[i])["input"])
    prompts += [[{"role": "user", "content": t}] for t in GENERAL_PROMPTS]
    rng.shuffle(prompts)
    return prompts[:n]


def traces(args):
    tok = tokenizer(args.model)
    prompts = calibration_prompts(args.n, args.seed, args.lcb_prepare, args.lcb_evaluated, args.mmlu)
    prompts = prompts[args.shard :: args.shards]
    eng = GenAIEngine(args.model, {"engine": {"dynamic_batching": {"max_batch_size": args.batch}}}, True)
    og = eng.og
    buf = eng.engine.create_event_buffer(256)
    queue = list(prompts)
    active = {}
    done = failed = 0
    with open(args.out, "a") as sink:
        while queue or active:
            while queue and len(active) < args.batch:
                p = queue.pop(0)
                ids = chat(tok, p, args.effort)
                req = eng.engine.create_request()
                turn = og.TurnOptions(req)
                turn.set_do_sample(True)
                turn.set_temperature(1.0)
                turn.set_top_p(0.95)
                turn.set_top_k(20)
                turn.set_max_generated_tokens(args.max_new)
                req.begin_turn(np.asarray(ids, dtype=np.int32), turn)
                active[id(req)] = (req, ids, [])
            for ev in eng.request_events(buf):
                st = active.get(id(ev.request))
                if st is None:
                    continue
                if ev.flags & og.EngineEventFlags.TOKEN:
                    st[2].append(int(ev.token))
                if ev.flags & (og.EngineEventFlags.TURN_FINISHED | og.EngineEventFlags.FAILED):
                    req, ids, out = st
                    req.close()
                    del active[id(ev.request)]
                    done += 1
                    if ev.flags & og.EngineEventFlags.FAILED:
                        # A failed turn's reply is partial: it is not a calibration sample.
                        failed += 1
                        print(f"[{done}/{len(prompts)}] {len(ids)} + {len(out)} FAILED: {ev.error_code}", flush=True)
                        continue
                    sink.write(json.dumps({"prompt_len": len(ids), "ids": ids + out}) + "\n")
                    sink.flush()
                    print(f"[{done}/{len(prompts)}] {len(ids)} + {len(out)}", flush=True)
    if failed:
        print(f"{failed} of {len(prompts)} turns failed and were not saved", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--model", type=Path, required=True)
    s.add_argument("--prompt", default="What is the capital of France? Answer in one word.")
    s.add_argument("--effort", default="low")
    s.add_argument("--max-new", type=int, default=256)
    s.add_argument("--cuda-graph", type=int, default=None)
    b = sub.add_parser("bench")
    b.add_argument("--model", type=Path, required=True)
    b.add_argument("--prompt", default=ESSAY)
    b.add_argument("--max-new", type=int, default=1024)
    b.add_argument("--prompt-tokens", type=int, default=0)
    b.add_argument("--corpus", default="/data/models/Muse-Glimmer-1.5-30B-ONNX-work/kld_ref/corpus.json")
    b.add_argument("--cuda-graph", type=int, default=1)
    b.add_argument("--save", type=Path, default=None)
    t = sub.add_parser("traces")
    t.add_argument("--model", type=Path, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--n", type=int, default=256)
    t.add_argument("--seed", type=int, default=1)
    t.add_argument("--shard", type=int, default=0)
    t.add_argument("--shards", type=int, default=1)
    t.add_argument("--batch", type=int, default=16)
    t.add_argument("--max-new", type=int, default=6144)
    t.add_argument("--effort", default="high")
    t.add_argument("--lcb-prepare", type=Path, required=True, help="directory of the LCB harness's prepare_lcb.py")
    t.add_argument("--lcb-evaluated", type=Path, required=True, help="JSONL of the evaluated LCB problems")
    t.add_argument("--mmlu", type=Path, required=True, help="MMLU-Pro sample JSONL (the evaluated 200 are skipped)")
    args = ap.parse_args()
    load_genai()
    {"smoke": smoke, "bench": bench, "traces": traces}[args.cmd](args)


if __name__ == "__main__":
    main()
