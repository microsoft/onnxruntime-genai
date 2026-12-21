# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""CPTC_INT8 / CPTC_INT8_VAR routed-expert quantization for NemoChonk (MoEPacked relu2 experts) with cptc_quant.

Calibration follows NariQ (arXiv 2611.26157): the statistics come from tokens the model itself writes, coding traces
(easy LiveCodeBench problems dated before the evaluated window) plus general replies (MMLU-Pro questions outside the
evaluated 200, a few open prompts), about 70:30, and only model-written positions count.

Stages (each writes under --work and can be rerun; worker stages shard over --gpus):
  traces       generate the calibration replies with an exported package (GenAI, model-card sampling).
  capture      teacher-force the traces through the PyTorch reference; per MoE layer save the latent expert inputs and
               routes (ids, mixing weights) of the model-written positions.
  quantize     per layer: routed per-expert Hessians of FC1 (latent) and FC2 (squared-ReLU) inputs, blended with the
               layer prior (PRIOR_TOKENS pseudo-routes), CPTC slabs at every rate in RATES and each (expert, rate)'s
               Hessian-weighted output error.
  sensitivity  per (layer, FC) KL of the reference under relative Gaussian noise on that FC's routed outputs.
  allocate     byte-exact budget at --bpw (target model, embedding and MTP excluded): fixed per-(layer, FC) rates
               (CPTC_INT8, exact DP) or per-expert rates (CPTC_INT8_VAR, Lagrangian) minimizing the predicted KL;
               writes <dir>/allocation.json (+ VAR containers) for build_package.py experts=cptc|cptc_var.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CKPT = Path(os.environ.get("NEMOCHONK_MODEL", "NemoChonk-Nano-95B-A7B-Preview"))
CPTC_QUANT = Path(os.environ.get("CPTC_QUANT", "cptc_quant"))
GENAI_WHEEL = os.environ.get("NEMOCHONK_GENAI_WHEEL", "")
PLUGIN = os.environ.get("NEMOCHONK_EP_LIB", "libonnxruntime_providers_cuda.so")
LCB_HUB = Path.home() / ".cache/huggingface/hub/datasets--livecodebench--code_generation_lite/snapshots"
LCB_PREPARE = Path(os.environ.get("NEMOCHONK_LCB_PREPARE", "."))  # dir of prepare_lcb.py: the evaluated prompt format
LCB_EVAL = Path(os.environ.get("NEMOCHONK_LCB_SAMPLES", "lcb_v6/samples.jsonl"))
MMLU = Path(os.environ.get("NEMOCHONK_MMLU_SAMPLES", "mmlu_pro_samples.jsonl"))
MMLU_EVAL_SAMPLES = 200  # eval_mmlu200.py picks lines[(i * n) // 200]
EXL3_TRACE = Path(os.environ.get("NEMOCHONK_EXL3_TRACE", "cal_trace.md"))  # ExLlamaV3 self-calibration conversations

RATES = (2.5, 3.0, 3.5, 4.0, 5.0)  # candidate CPTC rates (MoEPacked CPTC MoE rates are 1, 2, 2.5, 3, 3.5, 4, 5, 6)
LATENT, INTER, NUM_EXPERTS, TOP_K = 768, 4096, 512, 10
FC_DIMS = {1: (LATENT, INTER), 2: (INTER, LATENT)}  # (K, N) of the [K, N] matrices cptc_quant quantizes
PRIOR_TOKENS = 256.0  # pseudo-routes of the layer prior blended into every expert's Hessian
BATCH = 32  # experts per cptc_quant batch

GENERAL_PROMPTS = [
    (
        "Explain how a transformer language model is trained, from tokenization to the optimizer, for a software "
        "engineer who knows basic linear algebra."
    ),
    "Prove that there are infinitely many primes congruent to 3 modulo 4.",
    (
        "A train leaves city A at 9:00 at 80 km/h and another leaves city B, 400 km away, at 10:00 at 120 km/h towards A. "
        "When and where do they meet? Then redo the problem if the second train stops for 15 minutes halfway."
    ),
    (
        "Write a short story (about 600 words) about a lighthouse keeper who discovers that the light is being used to "
        "send messages."
    ),
    (
        "Compare PostgreSQL and SQLite for an embedded analytics feature in a desktop application. Recommend one and "
        "justify it."
    ),
    "What were the main causes of the 2008 financial crisis, and which regulatory changes followed it?",
    (
        "Derive the closed-form solution of ordinary least squares and discuss when the normal equations are numerically "
        "unstable."
    ),
    (
        "Translate the following into French, then explain any idioms that do not translate literally: 'It's raining "
        "cats and dogs, so let's not beat around the bush and call it a day.'"
    ),
    (
        "Design a rate limiter for a public REST API serving 50,000 requests per second across 20 servers. Discuss the "
        "algorithms, the data store and the failure modes."
    ),
    (
        "Explain the photoelectric effect and why it supported the photon model of light. Include a worked numerical "
        "example."
    ),
    (
        "Review this C function and list every bug: char* dup(const char* s) { char* d = malloc(strlen(s)); "
        "strcpy(d, s); return d; }"
    ),
    "Plan a one-week study schedule to learn the basics of Rust for an experienced C++ developer.",
]


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------


def zero_dead_channels(w: np.ndarray, rel: float = 1e-6) -> np.ndarray:
    """Zero the input rows / output columns of expert matrices w [B, K, N] whose RMS is below rel * the expert RMS.

    The checkpoint's MXFP4 experts keep hundreds of dead FC1 neurons per expert as ~1e-15 weights (E8M0 scales down to
    2^-63). cptc_quant divided each column by its RMS-derived scale plus a 1e-10 epsilon whose sign can cancel the
    scale, turning such a column into a large outlier that the Hadamard rotation smears over its 128-column group.
    Exact zeros take the quantizer's dead-channel path instead; the zeroed weights contribute nothing (bf16 products
    of ~1e-15 weights). cptc_quant 19859cf (branch tlwu/dead-channels-gpu-hessian) quantizes such channels as exact
    zeros itself; this stays so that the packages remain reproducible with earlier cptc_quant versions.
    """
    w = np.ascontiguousarray(w, dtype=np.float32)
    rms = np.sqrt(np.mean(w * w, axis=(1, 2), keepdims=True))
    col = np.sqrt(np.mean(w * w, axis=1, keepdims=True))
    row = np.sqrt(np.mean(w * w, axis=2, keepdims=True))
    return np.where((col < rel * rms) | (row < rel * rms), np.float32(0.0), w)


def moe_layers() -> list[int]:
    from pytorch_ref import Checkpoint  # noqa: PLC0415

    ck = Checkpoint(CKPT)
    return [i for i in range(ck.params["n_layers"]) if ck.has(f"layers.{i}.experts.0.w1.weight")]


def rate_tag(rate: float) -> str:
    return f"{rate:.1f}".replace(".", "p")


def slab_bytes(fc: int, rate: float) -> int:
    """Bytes of one expert's MoEPacked CPTC slab [N, row_bytes]."""
    from cptc_quant.quantize_linear import moe_cptc_slab_row_bytes  # noqa: PLC0415

    k, n = FC_DIMS[fc]
    return n * moe_cptc_slab_row_bytes(rate, k, n)


def spawn(stage: str, args, gpus: list[int], extra: list[str]):
    """Run `stage` as one worker process per GPU (CUDA_VISIBLE_DEVICES) and wait for all of them."""
    procs = []
    for shard, gpu in enumerate(gpus):
        log = args.work / f"{stage}_shard{shard}.log"
        cmd = [
            sys.executable,
            __file__,
            stage,
            "--work",
            str(args.work),
            "--worker",
            str(shard),
            "--shards",
            str(len(gpus)),
            *extra,
        ]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        with open(log, "w") as f:
            procs.append((shard, subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)))
    failed = [shard for shard, p in procs if p.wait() != 0]
    if failed:
        raise RuntimeError(f"{stage}: shards {failed} failed, see {args.work}/{stage}_shard*.log")


# ---------------------------------------------------------------------------------------------
# traces
# ---------------------------------------------------------------------------------------------


def calibration_prompts(n_code: int, n_general: int, seed: int) -> list[dict]:
    sys.path.insert(0, str(LCB_PREPARE))
    from prepare_lcb import SYSTEM, build_prompt  # noqa: PLC0415

    evaluated = {json.loads(line)["question_id"] for line in LCB_EVAL.read_text().splitlines() if line.strip()}
    snapshot = next(LCB_HUB.iterdir())
    pool, seen = [], set()
    for path in sorted(snapshot.glob("test*.jsonl")):
        with path.open() as f:
            for line in f:
                r = json.loads(line)
                qid = r["question_id"]
                if (
                    r["difficulty"] == "easy"
                    and r["contest_date"] < "2025-01-01"
                    and qid not in evaluated
                    and qid not in seen
                ):
                    seen.add(qid)
                    pool.append(
                        {
                            "question_id": qid,
                            "question_content": r["question_content"],
                            "starter_code": r.get("starter_code", ""),
                        }
                    )
    rng = random.Random(seed)
    rng.shuffle(pool)
    prompts = [
        {
            "kind": "code",
            "id": r["question_id"],
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": build_prompt(r)}],
        }
        for r in pool[:n_code]
    ]
    lines = MMLU.read_text().splitlines()
    evaluated_mmlu = {(i * len(lines)) // MMLU_EVAL_SAMPLES for i in range(MMLU_EVAL_SAMPLES)}
    others = [i for i in range(len(lines)) if i not in evaluated_mmlu]
    rng.shuffle(others)
    for i in others[: max(n_general - len(GENERAL_PROMPTS), 0)]:
        prompts.append({"kind": "mmlu", "id": f"mmlu_{i}", "messages": json.loads(lines[i])["input"]})
    prompts += [
        {"kind": "general", "id": f"general_{j}", "messages": [{"role": "user", "content": text}]}
        for j, text in enumerate(GENERAL_PROMPTS[:n_general])
    ]
    print(f"{len(pool)} eligible easy LCB problems; prompts: {n_code} code, {len(prompts) - n_code} general")
    return prompts


def exl3_prompts(path: Path = EXL3_TRACE) -> list[dict]:
    """First-turn user prompts of the ExLlamaV3 self-calibration trace (its Qwen system line is dropped; NemoChonk
    gets reasoning_effort="high" from its own chat template instead)."""
    import re  # noqa: PLC0415

    prompts, seen = [], set()
    for block in re.split(r"\n## Row ", path.read_text())[1:]:
        head = block.split("\n", 1)[0]
        m = re.search(r"conversation (\d+), turn 0\)", head)
        if not m or m.group(1) in seen:
            continue
        text = block.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]
        seen.add(m.group(1))
        prompts.append({"kind": "exl3", "id": f"exl3_{m.group(1)}", "messages": [{"role": "user", "content": text}]})
    return prompts


def traces_worker(args):
    if GENAI_WHEEL:
        sys.path.insert(0, GENAI_WHEEL)
    import onnxruntime_genai as og  # noqa: PLC0415
    from genai_smoke import EngineRunner  # noqa: PLC0415
    from mistral_common.protocol.instruct.messages import SystemMessage, UserMessage  # noqa: PLC0415
    from mistral_common.protocol.instruct.request import ChatCompletionRequest  # noqa: PLC0415
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer  # noqa: PLC0415

    mt = MistralTokenizer.from_file(str(CKPT / "tekken.json"))
    prompts = json.loads((args.work / "prompts.json").read_text())
    out_dir = args.work / "traces"
    mine = [
        i for i in range(len(prompts)) if i % args.shards == args.worker and not (out_dir / f"{i:04d}.json").exists()
    ]
    if not mine:
        return
    og.register_execution_provider_library("CUDAExecutionProvider", PLUGIN)
    cfg = og.Config(str(args.model))
    cfg.overlay(
        json.dumps(
            {
                "engine": {"dynamic_batching": {"max_batch_size": args.batch}},
                "search": {
                    "do_sample": True,
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 20,
                    "random_seed": args.seed + args.worker,
                },
            }
        )
    )
    engine = og.Engine(og.Model(cfg))
    runner = EngineRunner(og, engine, engine.create_event_buffer(256))
    active, queue = {}, list(mine)

    def start(i):
        p = prompts[i]
        msgs = [
            SystemMessage(content=m["content"]) if m["role"] == "system" else UserMessage(content=m["content"])
            for m in p["messages"]
        ]
        ids = mt.encode_chat_completion(ChatCompletionRequest(messages=msgs, reasoning_effort="high")).tokens
        req = engine.create_request()
        turn = og.TurnOptions(req)
        turn.set_do_sample(True)
        turn.set_temperature(1.0)
        turn.set_top_p(0.95)
        turn.set_top_k(20)
        turn.set_max_generated_tokens(args.max_new)
        req.begin_turn(np.asarray(ids, dtype=np.int32), turn)
        active[id(req)] = {"req": req, "i": i, "prompt": ids, "gen": []}

    while queue or active:
        while queue and len(active) < args.batch:
            start(queue.pop(0))
        for ev in runner.run():
            st = active.get(id(ev.request))
            if st is None:
                continue
            if ev.flags & og.EngineEventFlags.TOKEN:
                st["gen"].append(int(ev.token))
            failed = bool(ev.flags & og.EngineEventFlags.FAILED)
            if failed or ev.flags & og.EngineEventFlags.TURN_FINISHED:
                p = prompts[st["i"]]
                rec = {
                    "kind": p["kind"],
                    "id": p["id"],
                    "prompt": st["prompt"],
                    "gen": st["gen"],
                    "finish": "FAILED" if failed else str(ev.finish_reason),
                }
                (out_dir / f"{st['i']:04d}.json").write_text(json.dumps(rec))
                print(
                    f"[{args.worker}] {st['i']:4d} {p['kind']:7s} prompt {len(st['prompt']):5d} gen {len(st['gen']):5d} "
                    f"{rec['finish']}",
                    flush=True,
                )
                st["req"].close()
                del active[id(ev.request)]


def stage_traces(args):
    if args.worker is not None:
        traces_worker(args)
        return
    args.work.mkdir(parents=True, exist_ok=True)
    (args.work / "traces").mkdir(exist_ok=True)
    prompts_path = args.work / "prompts.json"
    if not prompts_path.exists():
        prompts = (
            exl3_prompts() if args.prompt_set == "exl3" else calibration_prompts(args.code, args.general, args.seed)
        )
        prompts_path.write_text(json.dumps(prompts))
    spawn(
        "traces",
        args,
        args.gpus,
        [
            "--model",
            str(args.model),
            "--batch",
            str(args.batch),
            "--max-new",
            str(args.max_new),
            "--seed",
            str(args.seed),
        ],
    )
    traces = [json.loads(p.read_text()) for p in sorted((args.work / "traces").glob("*.json"))]
    tokens = {}
    for t in traces:
        tokens[t["kind"]] = tokens.get(t["kind"], 0) + len(t["gen"])
    print(f"{len(traces)} traces, model-written tokens by kind: {tokens}")


def load_traces(work: Path) -> list[dict]:
    return [
        json.loads(p.read_text())
        for p in sorted((work / "traces").glob("*.json"))
        if json.loads(p.read_text())["finish"] != "FAILED"
    ]


# ---------------------------------------------------------------------------------------------
# capture
# ---------------------------------------------------------------------------------------------


def capture_worker(args):
    from pytorch_ref import NemoChonkRef  # noqa: PLC0415

    traces = load_traces(args.work)[args.worker :: args.shards]
    model = NemoChonkRef(str(CKPT), device="cuda:0", verbose=False)
    layer_of = {id(L): idx for idx, L in model.layers.items()}
    records: dict[int, list] = {}
    state = {"from": 0}
    original = model.routed_experts

    def hooked(L, routed_in):
        out, ids = original(L, routed_in)
        p = torch.sigmoid(torch.matmul(routed_in.float(), L["gate"].float().t()))
        sel = p.gather(1, ids)
        weights = sel * (3.16 / sel.sum(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny))
        keep = slice(state["from"], None)
        records.setdefault(layer_of[id(L)], []).append(
            (L["compress"](routed_in)[keep].cpu(), ids[keep].to(torch.int16).cpu(), weights[keep].cpu())
        )
        return out, ids

    model.routed_experts = hooked
    t0 = time.time()
    for n, t in enumerate(traces):
        toks = t["prompt"] + t["gen"]
        state["from"] = max(len(t["prompt"]) - 1, 0)  # positions predicting model-written tokens
        model.forward(torch.tensor(toks), logits_from=len(toks) - 1)
        print(f"[{args.worker}] {n + 1}/{len(traces)} {len(toks)} tokens {time.time() - t0:.0f}s", flush=True)
    out = args.work / "capture"
    for idx, recs in records.items():
        torch.save(
            {
                "latent": torch.cat([r[0] for r in recs]),
                "ids": torch.cat([r[1] for r in recs]),
                "weights": torch.cat([r[2] for r in recs]),
            },
            out / f"L{idx:02d}_shard{args.worker}.pt",
        )


def stage_capture(args):
    if args.worker is not None:
        capture_worker(args)
        return
    (args.work / "capture").mkdir(parents=True, exist_ok=True)
    spawn("capture", args, args.gpus, [])


def load_capture(work: Path, idx: int):
    parts = [torch.load(p) for p in sorted((work / "capture").glob(f"L{idx:02d}_shard*.pt"))]
    return (
        torch.cat([p["latent"] for p in parts]),
        torch.cat([p["ids"] for p in parts]),
        torch.cat([p["weights"] for p in parts]),
    )


# ---------------------------------------------------------------------------------------------
# quantize
# ---------------------------------------------------------------------------------------------


def expert_weights(idx: int, fc: int) -> torch.Tensor:
    """Layer idx FC1 / FC2 of every expert as the [E, K, N] float32 matrices cptc_quant takes (dead channels zeroed)."""
    from pytorch_ref import Checkpoint, dequant_mxfp4  # noqa: PLC0415

    ck = Checkpoint(CKPT)
    name = f"w{fc}"
    w = (
        torch.stack(
            [
                dequant_mxfp4(
                    ck.get(f"layers.{idx}.experts.{e}.{name}.weight").cuda(),
                    ck.get(f"layers.{idx}.experts.{e}.{name}.weight_scale").cuda(),
                    torch.float32,
                )
                for e in range(NUM_EXPERTS)
            ]
        )
        .transpose(1, 2)
        .contiguous()
    )  # [E, K, N]
    rms = w.pow(2).mean((1, 2), keepdim=True).sqrt()
    dead = (w.pow(2).mean(1, keepdim=True).sqrt() < 1e-6 * rms) | (w.pow(2).mean(2, keepdim=True).sqrt() < 1e-6 * rms)
    return w.masked_fill(dead, 0.0)


def routed_hessians(idx: int, work: Path, w1: torch.Tensor):
    """Per-expert routed Hessians sum_t w_t^2 x_t x_t^T of the FC1 (latent) and FC2 (relu2) inputs, their routed mass
    sum_t w_t^2, routed token counts and the per-unit-mass layer priors."""
    from pytorch_ref import relu2_clamped  # noqa: PLC0415

    latent, ids, weights = load_capture(work, idx)
    latent = latent.cuda()
    flat = ids.flatten().long().cuda()
    tok = torch.arange(ids.shape[0], device="cuda").repeat_interleave(TOP_K)
    wt = weights.flatten().cuda()
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=NUM_EXPERTS)
    h1 = torch.zeros(NUM_EXPERTS, LATENT, LATENT, device="cuda")
    h2 = torch.zeros(NUM_EXPERTS, INTER, INTER, device="cuda")
    mass = torch.zeros(NUM_EXPERTS, dtype=torch.float64)
    off = 0
    for e, c in enumerate(counts.tolist()):
        sel = order[off : off + c]
        off += c
        if c == 0:
            continue
        x = latent[tok[sel]]  # bf16 [c, 768]
        w = wt[sel].unsqueeze(-1)
        xs = x.float() * w
        h1[e] = xs.t() @ xs
        h = relu2_clamped(torch.matmul(x, w1[e].bfloat16())).float() * w  # [c, 4096]
        h2[e] = h.t() @ h
        mass[e] = float((w * w).sum())
    total = float(mass.sum())
    priors = (h1.sum(0) / total, h2.sum(0) / total)
    tau = PRIOR_TOKENS * total / float(counts.sum())  # mass of PRIOR_TOKENS average routes
    return h1, h2, mass, counts.cpu(), priors, tau


def quantize_worker(args):
    sys.path.insert(0, str(CPTC_QUANT))
    from cptc_quant.cuda_backend import CudaBackend  # noqa: PLC0415
    from cptc_quant.quantize_linear import quantize_experts_batch_cptc  # noqa: PLC0415

    be = CudaBackend(0)
    todo = args.layers or moe_layers()
    layers = [idx for n, idx in enumerate(todo) if n % args.shards == args.worker]
    # --rates adds a rate set to an existing work dir; its errors go to their own per-layer file.
    extra_rates = tuple(args.rates) if args.rates else None
    suffix = "_r" + "_".join(rate_tag(r) for r in extra_rates) if extra_rates else ""
    only = None  # --rates-from: each (layer, FC) at its allocated rate only
    if args.rates_from is not None:
        alloc = json.loads((args.rates_from / "allocation.json").read_text())["layers"]
        only = {(int(i), fc): (float(v[f"fc{fc}_rate"]),) for i, v in alloc.items() for fc in (1, 2)}
    for idx in layers:
        # A --rates-from selection gets its own completion record, so rerunning with another allocation (or the
        # default rate set) does not skip layers whose slabs at those rates were never generated.
        layer_suffix = f"_a{rate_tag(only[(idx, 1)][0])}_{rate_tag(only[(idx, 2)][0])}" if only else suffix
        done = args.work / "errors" / f"L{idx:02d}{layer_suffix}.npz"
        if done.exists():
            continue
        t0 = time.time()
        w = {1: expert_weights(idx, 1), 2: expert_weights(idx, 2)}
        h1, h2, mass, counts, priors, tau = routed_hessians(idx, args.work, w[1])
        print(
            f"[{args.worker}] L{idx} hessians {time.time() - t0:.0f}s, routes {int(counts.sum())}, "
            f"cold experts (<{PRIOR_TOKENS:.0f} routes) {int((counts < PRIOR_TOKENS).sum())}",
            flush=True,
        )
        result = {"mass": mass.numpy(), "counts": counts.numpy(), "tau": np.float64(tau)}
        for fc, hs in ((1, h1), (2, h2)):
            rates = only[(idx, fc)] if only else (extra_rates or RATES)
            prior = priors[fc - 1]
            signal = np.zeros(NUM_EXPERTS)
            errors = {r: np.zeros(NUM_EXPERTS) for r in rates}
            slabs = {r: [] for r in rates}
            for s in range(0, NUM_EXPERTS, BATCH):
                hb = hs[s : s + BATCH] + tau * prior  # importance-weighted Hessians (routed + prior pseudo-routes)
                wb = w[fc][s : s + BATCH]
                signal[s : s + BATCH] = torch.einsum("bkn,bkj,bjn->b", wb, hb, wb).double().cpu().numpy()
                h_unit = (hb / (mass[s : s + BATCH].cuda().float() + tau).view(-1, 1, 1)).cpu().numpy()
                w_np = wb.cpu().numpy()
                for r in rates:
                    slab, q, _, _ = quantize_experts_batch_cptc(
                        be, w_np, h_unit, r, refit_rounds=1, seed=1234 + idx * 1000 + s
                    )
                    d = wb - torch.from_numpy(q).cuda()
                    errors[r][s : s + BATCH] = torch.einsum("bkn,bkj,bjn->b", d, hb, d).double().cpu().numpy()
                    slabs[r].append(slab)
            for r in rates:
                np.save(args.work / "slabs" / f"L{idx:02d}_fc{fc}_r{rate_tag(r)}.npy", np.concatenate(slabs[r]))
                result[f"err_fc{fc}_r{rate_tag(r)}"] = errors[r]
            result[f"signal_fc{fc}"] = signal
            rel = {r: errors[r].sum() / signal.sum() for r in rates}
            print(
                f"[{args.worker}] L{idx} fc{fc} rel output error "
                + " ".join(f"{r}:{v:.4f}" for r, v in rel.items())
                + f"  {time.time() - t0:.0f}s",
                flush=True,
            )
        np.savez(done, **result)
        del w, h1, h2
        torch.cuda.empty_cache()


def stage_quantize(args):
    if args.worker is not None:
        quantize_worker(args)
        return
    for d in ("slabs", "errors"):
        (args.work / d).mkdir(parents=True, exist_ok=True)
    extra = ["--rates-from", str(args.rates_from)] if args.rates_from else []
    if args.rates:
        extra += ["--rates", ",".join(map(str, args.rates))]
    if args.layers:
        extra += ["--layers", ",".join(map(str, args.layers))]
    spawn("quantize", args, args.gpus, extra)


# ---------------------------------------------------------------------------------------------
# sensitivity
# ---------------------------------------------------------------------------------------------


def noisy_routed_experts(model, L, routed_in, fc: int, sigma: float, gen: torch.Generator):
    """pytorch_ref.NemoChonkRef.routed_experts with relative Gaussian noise on FC1 pre-activations (fc=1) or FC2
    outputs (fc=2) of every route: v + sigma * rms(v) * N(0, 1)."""
    from pytorch_ref import ROUTED_SCALE, dequant_mxfp4, relu2_clamped, rms_norm  # noqa: PLC0415

    def noise(v):
        rms = v.float().pow(2).mean(-1, keepdim=True).sqrt()
        n = torch.randn(v.shape, device=v.device, generator=gen)
        return (v.float() + sigma * rms * n).to(v.dtype)

    tokens = routed_in.shape[0]
    p = torch.sigmoid(torch.matmul(routed_in.float(), L["gate"].float().t()))
    ids = torch.sort(p + L["router_bias"], dim=-1, descending=True, stable=True).indices[:, :TOP_K]
    sel = p.gather(1, ids)
    weights = sel * (ROUTED_SCALE / sel.sum(-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny))
    latent = L["compress"](routed_in)
    products = torch.empty(tokens, TOP_K, LATENT, dtype=torch.bfloat16, device=routed_in.device)
    flat = ids.flatten()
    order = torch.argsort(flat, stable=True)
    experts, counts = torch.unique_consecutive(flat[order], return_counts=True)
    off = 0
    for e, c in zip(experts.tolist(), counts.tolist(), strict=True):
        pairs = order[off : off + c]
        off += c
        tok = pairs // TOP_K
        w1 = dequant_mxfp4(L["e_w1"][e].to(model.device), L["e_w1_scale"][e].to(model.device))
        w2 = dequant_mxfp4(L["e_w2"][e].to(model.device), L["e_w2_scale"][e].to(model.device))
        z = torch.matmul(latent[tok], w1.t())
        y = torch.matmul(relu2_clamped(noise(z) if fc == 1 else z), w2.t())
        products.view(-1, LATENT)[pairs] = noise(y) if fc == 2 else y
    z = rms_norm((weights.unsqueeze(-1) * products.float()).sum(1), L["latent_norm"])
    return L["expand"](z), ids


def sensitivity_worker(args):
    from pytorch_ref import NemoChonkRef  # noqa: PLC0415

    traces = load_traces(args.work)
    rng = random.Random(7)
    code = [t for t in traces if t["kind"] == "code"]
    general = [t for t in traces if t["kind"] != "code"]
    picked = rng.sample(code, min(len(code), args.sens_code)) + rng.sample(
        general, min(len(general), args.sens_general)
    )
    groups = [(idx, fc) for idx in moe_layers() for fc in (1, 2)][args.worker :: args.shards]
    model = NemoChonkRef(str(CKPT), device="cuda:0", verbose=False)
    layer_of = {id(L): idx for idx, L in model.layers.items()}
    original = model.routed_experts
    target = {"group": None}
    gen = torch.Generator(device="cuda")

    def hooked(L, routed_in):
        if target["group"] is not None and layer_of[id(L)] == target["group"][0]:
            return noisy_routed_experts(model, L, routed_in, target["group"][1], args.sigma, gen)
        return original(L, routed_in)

    model.routed_experts = hooked
    clean = []
    for t in picked:
        toks = (t["prompt"] + t["gen"])[: args.sens_len]
        start = max(len(t["prompt"]) - 1, 0)
        if start >= len(toks) - 1:
            continue
        target["group"] = None
        logp = torch.log_softmax(model.forward(torch.tensor(toks), logits_from=start)[:-1], -1)
        clean.append((toks, start, logp.half().cpu()))
    out = {}
    for group in groups:
        target["group"] = group
        gen.manual_seed(1000 + group[0] * 2 + group[1])
        kl_sum, n = 0.0, 0
        for toks, start, ref in clean:
            lq = torch.log_softmax(model.forward(torch.tensor(toks), logits_from=start)[:-1], -1)
            lp = ref.cuda().float()
            kl_sum += float((lp.exp() * (lp - lq)).sum())
            n += lp.shape[0]
        out[f"{group[0]}_{group[1]}"] = kl_sum / n
        print(f"[{args.worker}] L{group[0]} fc{group[1]} KL {kl_sum / n:.5f} over {n} positions", flush=True)
    (args.work / "sensitivity" / f"shard{args.worker}.json").write_text(json.dumps(out))


def stage_sensitivity(args):
    if args.worker is not None:
        sensitivity_worker(args)
        return
    (args.work / "sensitivity").mkdir(parents=True, exist_ok=True)
    spawn(
        "sensitivity",
        args,
        args.gpus,
        [
            "--sigma",
            str(args.sigma),
            "--sens-code",
            str(args.sens_code),
            "--sens-general",
            str(args.sens_general),
            "--sens-len",
            str(args.sens_len),
        ],
    )
    merged = {}
    for p in sorted((args.work / "sensitivity").glob("shard*.json")):
        merged.update(json.loads(p.read_text()))
    (args.work / "sensitivity.json").write_text(json.dumps({"sigma": args.sigma, "kl": merged}, indent=1))


# ---------------------------------------------------------------------------------------------
# allocate
# ---------------------------------------------------------------------------------------------


def target_param_count() -> tuple[int, int]:
    """(parameters of the text target model excluding the token embedding and the MTP head, routed-expert parameters).

    The checkpoint's vision tower is not part of the exported text model. MXFP4 expert tensors count their unpacked
    weights; their E8M0 block scales and the MXFP8 qscale tensors are quantization metadata, not parameters."""
    from pytorch_ref import Checkpoint  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415

    ck = Checkpoint(CKPT)
    total = experts = 0
    for shard in sorted(set(ck.weight_map.values())):
        with safe_open(str(ck.dir / shard), "pt") as f:
            for name in f.keys():  # noqa: SIM118 (safetensors handle, not a dict)
                if (
                    name.startswith(("mtp", "vision_encoder.", "patch_merger.", "vision_language_adapter."))
                    or name == "tok_embeddings.weight"
                    or name.endswith(".weight_scale")
                    or ".qscale" in name
                ):
                    continue
                count = int(np.prod(f.get_slice(name).get_shape()))
                if ".experts." in name:
                    count *= 2  # two E2M1 codes per byte
                    experts += count
                total += count
    return total, experts


def package_fixed_bytes(package: Path) -> int:
    """Bytes of every target initializer except the token embedding and the routed experts."""
    import onnx  # noqa: PLC0415

    m = onnx.load(str(package / "model.onnx"), load_external_data=False)
    total = 0
    for t in m.graph.initializer:
        ext = {kv.key: kv.value for kv in t.external_data}
        if ext.get("location") == "experts.onnx.data" or t.name == "model.embed_tokens.weight":
            continue
        total += int(ext["length"]) if "length" in ext else len(t.raw_data)
    return total


def predicted_kl(work: Path, rates=RATES):
    """Per (layer, FC): KL coefficient per unit relative output error and the per-(expert, rate) errors of `rates`
    (merged from the layer's error files of every quantized rate set)."""
    sens = json.loads((work / "sensitivity.json").read_text())
    sigma2 = sens["sigma"] ** 2
    groups = {}
    for idx in moe_layers():
        z = {}
        for path in sorted((work / "errors").glob(f"L{idx:02d}*.npz")):
            with np.load(path) as f:
                z.update({k: f[k] for k in f.files})
        for fc in (1, 2):
            coef = sens["kl"][f"{idx}_{fc}"] / sigma2 / z[f"signal_fc{fc}"].sum()
            err = np.stack([z[f"err_fc{fc}_r{rate_tag(r)}"] for r in rates], 1)  # [E, R]
            groups[(idx, fc)] = (coef, err)
    return groups


def lagrangian_assign(costs: list[np.ndarray], sizes: list[np.ndarray], budget: int):
    """Per item (rows of costs[g] [E, R] / sizes [R]) pick a rate minimizing sum(cost) with sum(size) <= budget:
    bisection on the Lagrange multiplier, then greedy upgrades by cost reduction per byte."""

    def pick(lam):
        return [np.argmin(c + lam * s[None, :], axis=1) for c, s in zip(costs, sizes, strict=True)]

    def used(choice):
        return sum(int(s[ch].sum()) for s, ch in zip(sizes, choice, strict=True))

    min_used = sum(int(s.min()) * len(c) for c, s in zip(costs, sizes, strict=True))
    if min_used > budget:
        raise ValueError(f"budget {budget} bytes is below the smallest-rate assignment ({min_used} bytes)")
    lo, hi = 0.0, 1.0
    while used(pick(hi)) > budget:
        hi *= 2
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if used(pick(mid)) > budget else (lo, mid)
    choice = pick(hi)
    spare = budget - used(choice)
    # Greedy: best cost reduction per extra byte among single-step upgrades that fit.
    while True:
        best = None
        for g, (c, s, ch) in enumerate(zip(costs, sizes, choice, strict=True)):
            up = np.minimum(ch + 1, len(s) - 1)
            gain = c[np.arange(len(ch)), ch] - c[np.arange(len(ch)), up]
            extra = s[up] - s[ch]
            ok = (extra > 0) & (extra <= spare) & (gain > 0)
            if ok.any():
                ratio = np.where(ok, gain / np.maximum(extra, 1), -1.0)
                e = int(ratio.argmax())
                if best is None or ratio[e] > best[0]:
                    best = (ratio[e], g, e, int(up[e]), int(extra[e]))
        if best is None:
            return choice
        _, g, e, r, extra = best
        choice[g][e] = r
        spare -= extra


def stage_allocate(args):
    sys.path.insert(0, str(CPTC_QUANT))
    from cptc_quant.bit_allocation import cptc_packed_type  # noqa: PLC0415
    from cptc_quant.quantize_linear import pack_cptc_var_container  # noqa: PLC0415

    params, expert_params = target_param_count()
    fixed = package_fixed_bytes(args.package)
    budget_total = int(args.bpw * params / 8)
    budget = budget_total - fixed
    rates = tuple(sorted(args.rates)) if args.rates else RATES
    sizes = {fc: np.array([slab_bytes(fc, r) for r in rates]) for fc in (1, 2)}
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    layers = {}
    if args.reuse_rates is not None:
        # Same per-(layer, FC) rates as another allocation, with this work dir's slabs (calibration-data comparison).
        src = json.loads((args.reuse_rates / "allocation.json").read_text())
        moe_bytes = 0
        for idx, v in src["layers"].items():
            r1, r2 = float(v["fc1_rate"]), float(v["fc2_rate"])
            moe_bytes += NUM_EXPERTS * (slab_bytes(1, r1) + slab_bytes(2, r2))
            layers[idx] = dict(
                v,
                **{
                    f"fc{fc}_file": os.path.relpath(
                        args.work / "slabs" / f"L{int(idx):02d}_fc{fc}_r{rate_tag(r)}.npy", out
                    )
                    for fc, r in ((1, r1), (2, r2))
                },
            )
        summary = {
            "mode": "fixed",
            "reuse_rates": str(args.reuse_rates),
            "bpw": 8 * (fixed + moe_bytes) / params,
            "params": params,
            "expert_params": expert_params,
            "fixed_bytes": fixed,
            "moe_bytes": moe_bytes,
            "expert_bpw": 8 * moe_bytes / expert_params,
            "package": str(args.package),
            "layers": layers,
        }
        (out / "allocation.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps({k: v for k, v in summary.items() if k != "layers"}, indent=1))
        return
    groups = predicted_kl(args.work, rates)
    keys = sorted(groups)
    if args.mode == "fixed":
        # Multiple-choice knapsack over (layer, FC) groups in MiB units (sizes rounded up, so the result fits).
        unit = 1 << 20
        cap = budget // unit
        if cap < 0:
            raise ValueError(f"no fixed-rate assignment fits the {budget}-byte expert budget")
        costs = [[groups[k][0] * groups[k][1][:, j].sum() for j in range(len(rates))] for k in keys]
        wts = [[int(-(-NUM_EXPERTS * sizes[k[1]][j] // unit)) for j in range(len(rates))] for k in keys]
        best = np.full(cap + 1, np.inf)
        best[0] = 0.0
        back = []
        for g in range(len(keys)):
            nxt = np.full(cap + 1, np.inf)
            arg = np.full(cap + 1, -1, dtype=np.int16)
            for j in range(len(rates)):
                w = wts[g][j]
                if w > cap:
                    continue
                cand = np.full(cap + 1, np.inf)
                cand[w:] = best[: cap + 1 - w] + costs[g][j]
                upd = cand < nxt
                nxt[upd], arg[upd] = cand[upd], j
            back.append(arg)
            best = nxt
        pos = int(np.argmin(best))
        if not np.isfinite(best[pos]):
            raise ValueError(f"no fixed-rate assignment fits the {budget}-byte expert budget")
        choice = {}
        for g in range(len(keys) - 1, -1, -1):
            j = int(back[g][pos])
            choice[keys[g]] = j
            pos -= wts[g][j]
        moe_bytes = sum(NUM_EXPERTS * int(sizes[k[1]][choice[k]]) for k in keys)
        for idx in sorted({k[0] for k in keys}):
            r1, r2 = rates[choice[(idx, 1)]], rates[choice[(idx, 2)]]
            layers[str(idx)] = {
                "fc1_rate": r1,
                "fc2_rate": r2,
                "fc1_packed_type": cptc_packed_type(r1),
                "fc2_packed_type": cptc_packed_type(r2),
                "fc1_file": os.path.relpath(args.work / "slabs" / f"L{idx:02d}_fc1_r{rate_tag(r1)}.npy", out),
                "fc2_file": os.path.relpath(args.work / "slabs" / f"L{idx:02d}_fc2_r{rate_tag(r2)}.npy", out),
            }
        pred = float(sum(costs[keys.index(k)][choice[k]] for k in keys))
    else:
        if args.match_bytes:
            budget = int(json.loads((args.match_bytes / "allocation.json").read_text())["moe_bytes"])
        header = 2 * len(moe_layers()) * (((24 + 16 * NUM_EXPERTS) + 63) // 64 * 64)
        costs = [groups[k][0] * groups[k][1] for k in keys]
        choice = lagrangian_assign(costs, [sizes[k[1]] for k in keys], budget - header)
        moe_bytes = header + sum(int(sizes[k[1]][ch].sum()) for k, ch in zip(keys, choice, strict=True))
        pred = float(sum(c[np.arange(NUM_EXPERTS), ch].sum() for c, ch in zip(costs, choice, strict=True)))
        by_key = dict(zip(keys, choice, strict=True))
        for idx in sorted({k[0] for k in keys}):
            entry = {}
            for fc in (1, 2):
                ch = by_key[(idx, fc)]
                expert_rates = [rates[j] for j in ch]
                slabs = {
                    j: np.load(args.work / "slabs" / f"L{idx:02d}_fc{fc}_r{rate_tag(rates[j])}.npy", mmap_mode="r")
                    for j in set(ch.tolist())
                }
                k, n = FC_DIMS[fc]
                blob = pack_cptc_var_container([np.asarray(slabs[j][e]) for e, j in enumerate(ch)], expert_rates, k, n)
                np.save(out / f"L{idx:02d}_fc{fc}.npy", blob)
                entry.update(
                    {
                        f"fc{fc}_file": f"L{idx:02d}_fc{fc}.npy",
                        f"fc{fc}_packed_type": 141,
                        f"fc{fc}_rates": {str(r): expert_rates.count(r) for r in rates},
                        f"fc{fc}_mean_rate": float(np.mean(expert_rates)),
                    }
                )
            layers[str(idx)] = entry
    total_bytes = fixed + moe_bytes
    summary = {
        "mode": args.mode,
        "target_bpw": args.bpw,
        "bpw": 8 * total_bytes / params,
        "params": params,
        "expert_params": expert_params,
        "fixed_bytes": fixed,
        "moe_bytes": moe_bytes,
        "expert_bpw": 8 * moe_bytes / expert_params,
        "predicted_kl": pred,
        "rates": list(rates),
        "package": str(args.package),
        "layers": layers,
    }
    (out / "allocation.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "layers"}, indent=1))
    if args.mode == "fixed":
        hist = {}
        for v in layers.values():
            for fc in (1, 2):
                key = f"fc{fc}:{v[f'fc{fc}_rate']}"
                hist[key] = hist.get(key, 0) + 1
        print("rates", dict(sorted(hist.items())))


# ---------------------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=["traces", "capture", "quantize", "sensitivity", "allocate"])
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--gpus", type=lambda s: [int(x) for x in s.split(",")], default=[0])
    ap.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--shards", type=int, default=1, help=argparse.SUPPRESS)
    # traces
    ap.add_argument("--model", type=Path, default=None, help="Package generating the calibration traces")
    ap.add_argument(
        "--prompt-set",
        choices=["nariq", "exl3"],
        default="nariq",
        help="nariq: easy pre-2025 LiveCodeBench + MMLU-Pro outside the evaluated 200 + open prompts; "
        "exl3: first-turn prompts of the ExLlamaV3 self-calibration trace",
    )
    ap.add_argument("--code", type=int, default=80)
    ap.add_argument("--general", type=int, default=160)
    ap.add_argument("--max-new", type=int, default=8192)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    # sensitivity
    ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--sens-code", type=int, default=6)
    ap.add_argument("--sens-general", type=int, default=6)
    ap.add_argument("--sens-len", type=int, default=3072)
    # allocate
    ap.add_argument("--mode", choices=["fixed", "var"], default="fixed")
    ap.add_argument("--bpw", type=float, default=3.6)
    ap.add_argument("--package", type=Path, default=None, help="Package whose non-expert target bytes count as fixed")
    ap.add_argument("--match-bytes", type=Path, default=None, help="var: use this fixed allocation's MoE bytes")
    ap.add_argument(
        "--reuse-rates",
        type=Path,
        default=None,
        help="fixed: take the per-(layer, FC) rates of this allocation dir instead of optimizing",
    )
    # quantize
    ap.add_argument(
        "--rates-from",
        type=Path,
        default=None,
        help="Quantize each (layer, FC) only at the rate of this allocation dir",
    )
    ap.add_argument(
        "--layers",
        type=lambda s: [int(x) for x in s.split(",")],
        default=None,
        help="Only these MoE layers (default: all)",
    )
    ap.add_argument(
        "--rates",
        type=lambda s: [float(x) for x in s.split(",")],
        default=None,
        help="quantize: add this rate set to the work dir; allocate: candidate rates (default: RATES)",
    )
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(CPTC_QUANT))
    {
        "traces": stage_traces,
        "capture": stage_capture,
        "quantize": stage_quantize,
        "sensitivity": stage_sensitivity,
        "allocate": stage_allocate,
    }[args.stage](args)


if __name__ == "__main__":
    main()
