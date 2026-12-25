# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""Teacher-forced expected acceptance length (TF-EAL) of the Qwen4 DSpine2 drafter next to DFlash2.

Runs in the PyTorch Qwen4 harness (the ``qwen4`` / ``muse`` packages of the ``qwen4-ubtree`` checkout, put on
``PYTHONPATH``) so that both drafters see exactly the same target, rollouts and acceptance rule:

  PYTHONPATH=~/git/ubtree python dspine2_tf_eal.py --method dspine2 --out reports/tf/dspine2_b8
  PYTHONPATH=~/git/ubtree python dspine2_tf_eal.py --method dflash2:8 --out reports/tf/dflash2_b8

Every ``--stride`` committed tokens of a rollout the drafter proposes a block, the target verifies it and the
expected accepted length is computed in closed form; the AL is the harmonic mean of the per-position expected
step lengths. ``--tail`` names the DSpine2 proposals to score, all at the same positions (paired): the greedy
``chain``, a chain ``sample``d from the tail's softmax, or the best-first ``tree`` of the tail walk. Lossless
verification accepts a deterministic proposal ``t`` of node ``u`` with probability ``p_u(t)``, and at ``T = 0``
the greedy match length. The DSpine2 state comes from the target engine itself: the target features of the last
committed row, the engine's QSA key/value cache and indexer selection of that row, the committed GDN state and
the last three committed GDN layer inputs.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import dspine2_quantize as quant
import dspine2_reference as ref
import numpy as np
import torch

DEFAULT_DRAFT = "/data/models/Qwen4-35B-A3B-DSpine2-b8"
DEFAULT_ROLLOUTS = "/home/tlwu/ubtree_qwen4/eval/rollouts_t1.jsonl"
TAPS = list(ref.AUX_LAYERS)


class DSpine2DraftEngine:
    """The target state of the harness as DSpine2 reads it (``reset`` / ``extend_context``), and its proposals."""

    def __init__(self, engine, draft: ref.DSpine2Draft) -> None:
        if list(engine.capture) != TAPS:
            raise ValueError(f"the target engine must capture layers {TAPS}, got {engine.capture}")
        self.engine = engine
        self.draft = draft
        self.device = engine.device
        hidden = draft.spec.hidden_size
        batch = engine.max_batch
        self.h_prev = torch.zeros((batch, hidden), dtype=torch.bfloat16, device=self.device)
        self.aux_prev = torch.zeros((batch, 5, hidden), dtype=torch.bfloat16, device=self.device)
        self.gdn_rows = {layer: torch.zeros((batch, 3, hidden), dtype=torch.bfloat16, device=self.device) for layer in ref.GDN_LAYERS}
        self.gdn_valid = torch.zeros((batch, 3), dtype=torch.bool, device=self.device)
        self.selection = {}
        original = engine._prefill_indices

        def record(q_index, slot, iq, positions, chunk=2048):
            out = original(q_index, slot, iq, positions, chunk)
            self.selection[(slot, q_index)] = out[-1].clone()
            return out

        engine._prefill_indices = record

    def reset(self, slot: int) -> None:
        self.h_prev[slot].zero_()
        self.aux_prev[slot].zero_()
        self.gdn_valid[slot].zero_()
        for rows in self.gdn_rows.values():
            rows[slot].zero_()
        for key in [key for key in self.selection if key[0] == slot]:
            del self.selection[key]

    @torch.no_grad()
    def extend_context(self, slot: int, final_last: torch.Tensor, aux: torch.Tensor) -> None:
        """``aux`` [n, 7 * hidden]: the taps of the newly committed rows; ``final_last``: the last row's final hidden."""

        rows = aux.shape[0]
        taps = aux.view(rows, len(TAPS), -1)
        self.h_prev[slot] = final_last
        self.aux_prev[slot] = taps[-1, list(ref.FEATURE_AUX_INDICES)]
        for layer, rolling in self.gdn_rows.items():
            history = torch.cat((rolling[slot], taps[:, ref.GDN_AUX_INDICES[layer]]), dim=0)
            rolling[slot] = history[-3:]
        flags = torch.cat((self.gdn_valid[slot], torch.ones(rows, dtype=torch.bool, device=self.device)))
        self.gdn_valid[slot] = flags[-3:]

    @torch.no_grad()
    def context(self, slots: Sequence[int], anchors: torch.Tensor) -> ref.TailContext:
        """The drafter's block states and shortlist for the anchors [B]: everything before the tail walk."""

        engine, dev = self.engine, self.device
        slot_ids = torch.tensor(list(slots), device=dev)
        committed = torch.tensor([engine.lengths[s] for s in slots], dtype=torch.long, device=dev)
        positions, counts = {}, {}
        for lid in ref.QSA_LAYERS:
            q_index = engine.qsa_index[lid]
            listing = torch.stack([self.selection[(s, q_index)] for s in slots])
            groups = torch.div(listing[:, : ref.K_SEL : ref.COMPRESS_RATIO], ref.COMPRESS_RATIO, rounding_mode="floor")
            positions[lid], counts[lid] = ref.normalize_qsa_positions(groups, committed)

        def read_kv(lid, pos, cnt):
            q_index = engine.qsa_index[lid]
            rows = pos.long().clamp_min(0) + slot_ids[:, None] * engine.max_len
            return engine.k_cache[q_index][rows], engine.v_cache[q_index][rows]

        return self.draft.trunk(
            anc_tok=anchors,
            anc_pos=committed,
            valid_prev=committed > 0,
            h_prev=self.h_prev[slot_ids],
            aux_prev=self.aux_prev[slot_ids],
            qsa_positions=positions,
            qsa_counts=counts,
            qsa_kv_reader=read_kv,
            gdn_states={lid: engine.ssm[engine.gdn_index[lid]][slot_ids] for lid in ref.GDN_LAYERS},
            gdn_bnd_x={lid: self.gdn_rows[lid][slot_ids] for lid in ref.GDN_LAYERS},
            gdn_bnd_valid=self.gdn_valid[slot_ids],
        )

    @torch.no_grad()
    def propose(self, policy: TailPolicy, context: ref.TailContext, anchors: torch.Tensor):
        """``(tokens, depths, parents, ancestors, q)`` [1, N] of one request; ``q`` [1, N] is the probability each
        node was sampled with, or 0 for a deterministic proposal."""

        dev = self.device
        q = None
        if policy.kind == "tree":
            tree = self.draft.tail_tree(context, anchors, policy.budget, policy.temperature)
            tokens, parents, depths = tree.tokens, tree.parents, tree.depths
        else:
            if policy.kind == "chain":
                proposals = self.draft.tail_chain(context, anchors)[0].tolist()
            else:
                proposals, q = self._sampled_chain(context, anchors, policy.temperature)
            tokens = [int(anchors[0]), *proposals]
            parents, depths = list(range(-1, len(proposals))), list(range(len(tokens)))
        nodes = len(tokens)
        ancestors = torch.eye(nodes, dtype=torch.bool)
        for node in range(1, nodes):
            ancestors[node] |= ancestors[parents[node]]
        chances = torch.tensor([[0.0, *q]]) if q else torch.zeros((1, nodes))
        return (
            torch.tensor([tokens], device=dev),
            torch.tensor([depths], device=dev),
            torch.tensor([parents], device=dev),
            ancestors[None].to(dev),
            chances.to(dev),
        )

    def _sampled_chain(self, context, anchors, temperature: float):
        draft = self.draft
        k_tail, v_tail = draft.tail_buffers(1, ref.NUM_PROPOSALS)
        token, tokens, chances = anchors.long(), [], []
        for s in range(ref.NUM_PROPOSALS):
            path = torch.arange(s + 1, device=self.device)[None]
            probs = (draft.tail_step(context, s, token, s, path, k_tail, v_tail) / temperature).softmax(-1)
            pick = torch.multinomial(probs, 1)
            token = context.candidates[:, s].long().gather(1, pick)[:, 0]
            tokens.append(int(token))
            chances.append(float(probs.gather(1, pick)))
        return tokens, chances


@dataclass(frozen=True)
class TailPolicy:
    """How the tail walk's distribution becomes a proposal: ``chain`` (greedy), ``sample:<temperature>`` (a sampled
    chain) or ``tree:<budget>[:<temperature>]`` (best-first deterministic tree)."""

    name: str
    kind: str
    budget: int = ref.NUM_PROPOSALS
    temperature: float = 1.0

    @classmethod
    def parse(cls, text: str) -> TailPolicy:
        kind, *values = text.split(":")
        if kind == "chain" and not values:
            return cls(text, kind)
        if kind == "sample" and len(values) == 1:
            return cls(text, kind, temperature=float(values[0]))
        if kind == "tree" and len(values) in (1, 2):
            return cls(text, kind, int(values[0]), float(values[1]) if len(values) == 2 else 1.0)
        raise ValueError(f"unknown tail policy {text!r}: chain, sample:<temperature> or tree:<budget>[:<temperature>]")


def build_target_engine(target, taps, *, max_len: int, block: int, use_graphs: bool):
    from qwen4.harness.target_engine import Qwen4TargetEngine

    return Qwen4TargetEngine(
        target,
        max_batch=1,
        max_len=max_len,
        capture_layers=taps,
        max_nodes=max(block, 16),
        max_depth=max(15, block - 1),
        moe_backend="grouped",
        use_graphs=use_graphs,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True, help="dspine2[:<draft dir>] or dflash2:<block>[:<draft dir>]")
    parser.add_argument("--rollouts", default=DEFAULT_ROLLOUTS)
    parser.add_argument("--suites", nargs="*", default=None)
    parser.add_argument("--per-suite", type=int, default=12)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--max-new", type=int, default=4096, help="positions evaluated per rollout")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ngram-device", default="cpu", help="device of the 41 GB PLE n-gram table (cpu disables CUDA graphs)")
    parser.add_argument("--vocab-topk", default="tencent", choices=["tencent", "exact"])
    parser.add_argument(
        "--quant",
        default="none",
        help="weight-only quantization policy of the drafter (dspine2_quantize.QuantPolicy.parse), applied as "
        "quantize-dequantize: the acceptance length of a MatMulNBits package before it is built",
    )
    parser.add_argument("--quant-method", default="mse", choices=["mse", "max"], help="4-bit scale search of --quant")
    parser.add_argument(
        "--tail", nargs="+", default=["chain"], help="DSpine2 proposals: chain, sample:<temperature>, tree:<budget>[:<temperature>]"
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    policies = [TailPolicy.parse(text) for text in args.tail]

    from muse.eval.tf_eal import _estimates, make_expectation_post
    from muse.harness.draft_engine import DraftEngine
    from muse.harness.speculative import SamplingParams, chain_structure, make_draft_post
    from qwen4.eval.bench_e2e import parse_method
    from qwen4.target import CAPTURE_LAYER_OUTPUT, load_qwen4_text_target

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    sampling = SamplingParams(temperature=args.temperature, top_k=args.top_k, top_p=args.top_p)
    use_graphs = args.ngram_device == "cuda" or args.ngram_device is None
    target = load_qwen4_text_target(device=device, ngram_device=args.ngram_device)

    name, _, option = args.method.partition(":")
    dspine2 = name == "dspine2"
    if dspine2:
        draft_dir = option or DEFAULT_DRAFT
        block = ref.NUM_PROPOSALS + 1
        method = None
        draft_model = None
    else:
        method, draft_model, block = parse_method(args.method, device)
        if method.name != "dflash2":
            raise ValueError("only dspine2 and dflash2 are supported")

    grouped: dict = defaultdict(list)
    for line in open(args.rollouts, encoding="utf-8"):
        row = json.loads(line)
        if (args.suites and row["suite"] not in args.suites) or len(grouped[row["suite"]]) >= args.per_suite:
            continue
        if len(row["output_ids"]) > args.stride:
            grouped[row["suite"]].append(row)
    max_len = max(len(r["prompt_ids"]) + min(len(r["output_ids"]), args.max_new) for rs in grouped.values() for r in rs)
    max_len += 256

    if dspine2:
        spec = ref.load_spec(draft_dir)
        raw = ref.load_checkpoint(draft_dir)
        draft = ref.DSpine2Draft(spec, raw, target.embed_weight, target.model.lm_head_weight, device, vocab_topk=args.vocab_topk)
        quantized = quant.fake_quantize_draft(draft, quant.QuantPolicy.parse(args.quant, args.quant_method))
        if quantized:
            print(f"fake-quantized {len(quantized)} drafter weights: {args.quant} ({args.quant_method})", flush=True)
        engine = build_target_engine(target, TAPS, max_len=max_len, block=block, use_graphs=use_graphs)
        draft_engine = DSpine2DraftEngine(engine, draft)
    else:
        taps = target.capture_layers(draft_model.target_layer_ids, CAPTURE_LAYER_OUTPUT)
        engine = build_target_engine(target, taps, max_len=max_len, block=block, use_graphs=use_graphs)
        draft_engine = DraftEngine(draft_model, target, max_batch=1, max_len=max_len, block=block, block_causal=True)
        draft_engine.post = make_draft_post(method, draft_model, target, sampling, compile=True)
    engine.post = make_expectation_post(target, sampling, max_depth=block - 1)
    chain = chain_structure(1, block - 1, device)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    start_time = time.time()

    def extend(final_last, aux):
        if dspine2:
            draft_engine.extend_context(0, final_last, aux)
        else:
            draft_engine.extend_context(0, aux)

    def proposals(anchors):
        """``(name, tokens, depths, parents, ancestors, layout)`` per policy; ``layout`` as ``expected_accept`` reads it."""

        if not dspine2:
            outputs = draft_engine.propose([0], anchors)
            yield args.method, outputs[1], *chain, outputs[2:]
            return
        context = draft_engine.context([0], anchors)
        for policy in policies:
            tokens, depths, parents, ancestors, chances = draft_engine.propose(policy, context, anchors)
            layout = (chances > 0, chances, torch.zeros_like(tokens)[..., None], torch.zeros_like(chances)[..., None])
            yield policy.name, tokens, depths, parents, ancestors, layout

    names = [policy.name for policy in policies] if dspine2 else [args.method]
    summaries = {
        name: {"method": args.method, "tail": name, "sampling": vars(sampling), "stride": args.stride, "suites": {}} for name in names
    }
    per_point = {name: {} for name in names}
    for suite, rows in grouped.items():
        values, capped = defaultdict(list), defaultdict(list)
        for row in rows:
            out = row["output_ids"][: args.max_new]
            engine.reset(0)
            draft_engine.reset(0)
            final_last, aux = engine.prefill(0, torch.tensor(row["prompt_ids"], device=device))
            extend(final_last, aux)
            for t in range(0, len(out) - 1, args.stride):
                anchors = torch.tensor([out[t]], device=device)
                for name, tokens, depths, parents, ancestors, layout in proposals(anchors):
                    valid = torch.ones_like(tokens, dtype=torch.bool)
                    post_inputs = (tokens, parents, valid) if sampling.greedy else (tokens, parents, valid, *layout)
                    verify = engine.verify([0], tokens, depths, ancestors, post_inputs)
                    values[name].append(float(verify.extra[0][0]))
                    capped[name].append(float(verify.extra[1][0]))
                final_last, aux = engine.prefill(0, torch.tensor(out[t : t + args.stride], device=device))
                extend(final_last, aux)
        for name in names:
            per_point[name][suite] = lengths = 1.0 + np.asarray(values[name])
            stats = {"points": int(lengths.size), **_estimates(lengths), "p_full_depth": float(np.mean(capped[name]))}
            summaries[name]["suites"][suite] = stats
            print(
                f"{suite:24s} {name:16s} points {stats['points']:6d} AL {stats['al']:.3f} +- {stats['al_stderr']:.3f}"
                f" (arithmetic {stats['eal_mean']:.3f}, P(full depth) {stats['p_full_depth']:.3f}) ({time.time() - start_time:.0f}s)",
                flush=True,
            )
    for name in names:
        every = np.concatenate(list(per_point[name].values()))
        summaries[name]["overall"] = {"points": int(every.size), **_estimates(every)}
        out = args.out if len(names) == 1 else f"{args.out}.{name.replace(':', '_')}"
        Path(out + ".json").write_text(json.dumps(summaries[name], indent=1))
        np.savez(out + ".npz", **per_point[name])
        print("overall", name, json.dumps(summaries[name]["overall"]))


if __name__ == "__main__":
    main()
