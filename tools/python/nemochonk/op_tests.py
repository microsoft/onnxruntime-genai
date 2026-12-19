# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
# ruff: noqa: N806, PLC0415
"""Single-node CUDA checks of the operators the NemoChonk export relies on, against torch references.

  python op_tests.py fp8 | dsa | qmoe [--experts mxfp4|int4] | cptc | cptc_var
Select the GPU with CUDA_VISIBLE_DEVICES.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper
from ort_runner import _ONNX_FROM_TORCH, DEFAULT_PLUGIN
from pytorch_ref import dequant_mxfp4, relu2_clamped, round_fp8_blocks

MS = "com.microsoft"


def session(graph):
    import onnxruntime as ort

    try:
        ort.register_execution_provider_library("CUDAExecutionProvider", DEFAULT_PLUGIN)
    except Exception as exc:
        if "already" not in str(exc).lower():
            raise
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21), helper.make_opsetid(MS, 1)])
    model.ir_version = 10
    path = Path(tempfile.mkdtemp()) / "m.onnx"
    onnx.save(model, str(path), save_as_external_data=True, all_tensors_to_one_file=True, location="m.onnx.data")
    so = ort.SessionOptions()
    so.add_provider_for_devices([d for d in ort.get_ep_devices() if d.ep_name == "CUDAExecutionProvider"][:1], {})
    return ort.InferenceSession(str(path), sess_options=so)


def run(sess, feeds: dict, outputs: dict, cpu_inputs=()):
    io = sess.io_binding()
    for name, t in feeds.items():
        if name in cpu_inputs:
            io.bind_cpu_input(name, t.cpu().numpy())
        else:
            io.bind_input(name, "cuda", 0, _ONNX_FROM_TORCH[t.dtype], list(t.shape), t.data_ptr())
    for name, t in outputs.items():
        io.bind_output(name, "cuda", 0, _ONNX_FROM_TORCH[t.dtype], list(t.shape), t.data_ptr())
    torch.cuda.synchronize()
    sess.run_with_iobinding(io)
    torch.cuda.synchronize()


def vi(name, dtype, shape):
    return helper.make_tensor_value_info(name, dtype, shape)


# ---------------------------------------------------------------------------------------------


def test_fp8():
    node = helper.make_node("Fp8BlockRoundTrip", ["x"], ["y"], domain=MS, block_size=128)
    sess = session(
        helper.make_graph(
            [node], "g", [vi("x", TensorProto.BFLOAT16, ["n", 512])], [vi("y", TensorProto.BFLOAT16, ["n", 512])]
        )
    )
    torch.manual_seed(0)
    x = (torch.randn(1000, 512, device="cuda") * torch.logspace(-6, 3, 1000, device="cuda")[:, None]).bfloat16()
    x[3] = 0
    y = torch.empty_like(x)
    run(sess, {"x": x}, {"y": y})
    ref = round_fp8_blocks(x, 128)
    print("fp8 round trip: mismatches", int((y != ref).sum()), "of", y.numel())
    return int((y != ref).sum()) == 0


def dsa_reference(q, k, w, cu, past, key_state, topk, fp8):
    """Returns per-token sorted selection lists and the updated key state."""
    key_state = key_state.clone()
    sel = []
    B = len(past)
    qh = q.view(q.shape[0], -1, 128)
    if fp8:
        qh = round_fp8_blocks(qh, 128)
        k = round_fp8_blocks(k, 128)
    for b in range(B):
        for i in range(cu[b], cu[b + 1]):
            key_state[b, past[b] + i - cu[b]] = k[i]
    for b in range(B):
        for i in range(cu[b], cu[b + 1]):
            p = past[b] + i - cu[b]
            vis = p + 1
            if vis <= topk:
                sel.append(list(range(vis)))
                continue
            dots = torch.einsum("hd,pd->hp", qh[i].float(), key_state[b, :vis].float())
            scores = (dots.clamp_min(0) * w[i].float()[:, None]).sum(0)
            order = torch.sort(scores, descending=True, stable=True).indices[:topk]
            sel.append(sorted(order.tolist()))
    return sel, key_state


def test_dsa(fp8=True):
    H, D, C, topk = 4, 128, 6144, 2048
    nodes = [
        helper.make_node(
            "PackedDsaIndexer",
            ["q", "k", "w", "cu", "past", "ks", "kb", "kl", "meta"],
            ["sel", "cnt", "ks_out", "kb_out", "kl_out"],
            domain=MS,
            index_topk=topk,
            state_capacity=C,
            fp8_round=int(fp8),
        )
    ]
    inputs = [
        vi("q", TensorProto.BFLOAT16, ["n", H * D]),
        vi("k", TensorProto.BFLOAT16, ["n", D]),
        vi("w", TensorProto.BFLOAT16, ["n", H]),
        vi("cu", TensorProto.INT32, ["b1"]),
        vi("past", TensorProto.INT32, ["b"]),
        vi("ks", TensorProto.BFLOAT16, ["b", C, D]),
        vi("kb", TensorProto.BFLOAT16, ["b", 1, D]),
        vi("kl", TensorProto.INT32, ["b", 2]),
        vi("meta", TensorProto.INT32, [5]),
    ]
    outputs = [
        vi("sel", TensorProto.INT32, ["n", topk]),
        vi("cnt", TensorProto.INT32, ["n"]),
        vi("ks_out", TensorProto.BFLOAT16, ["b", C, D]),
        vi("kb_out", TensorProto.BFLOAT16, ["b", 1, D]),
        vi("kl_out", TensorProto.INT32, ["b", 2]),
    ]
    sess = session(helper.make_graph(nodes, "g", inputs, outputs))
    torch.manual_seed(1)
    ok = True
    # Each case: list of (past_len, new_tokens) per request.
    for case in ([(0, 37)], [(0, 3000)], [(2040, 20)], [(4000, 1), (100, 5), (2047, 2)], [(0, 1500), (3000, 300)]):
        B = len(case)
        past = [p for p, _ in case]
        lens = [n for _, n in case]
        cu = [0]
        for n in lens:
            cu.append(cu[-1] + n)
        N = cu[-1]
        ks = torch.zeros(B, C, D, dtype=torch.bfloat16, device="cuda")
        for b in range(B):  # pre-existing keys
            ks[b, : past[b]] = round_fp8_blocks(torch.randn(past[b], D, device="cuda").bfloat16(), 128)
        q = torch.randn(N, H * D, device="cuda").bfloat16()
        k = torch.randn(N, D, device="cuda").bfloat16()
        w = torch.randn(N, H, device="cuda").bfloat16()
        sel = torch.empty(N, topk, dtype=torch.int32, device="cuda")
        cnt = torch.empty(N, dtype=torch.int32, device="cuda")
        kb = torch.zeros(B, 1, D, dtype=torch.bfloat16, device="cuda")
        kl = torch.zeros(B, 2, dtype=torch.int32, device="cuda")
        total = max(p + n for p, n in case)
        feeds = {
            "q": q,
            "k": k,
            "w": w,
            "cu": torch.tensor(cu, dtype=torch.int32, device="cuda"),
            "past": torch.tensor(past, dtype=torch.int32, device="cuda"),
            "ks": ks,
            "kb": kb,
            "kl": kl,
            "meta": torch.tensor([max(lens), 0, total, 0, total], dtype=torch.int32),
        }
        ref_sel, ref_ks = dsa_reference(q, k, w, cu, past, ks, topk, fp8)
        run(sess, feeds, {"sel": sel, "cnt": cnt, "ks_out": ks, "kb_out": kb, "kl_out": kl}, cpu_inputs=("meta",))
        bad = 0
        for i in range(N):
            c = int(cnt[i])
            got = sel[i, :c].tolist()
            if got != ref_sel[i] or (c < topk and int(sel[i, c:].max()) != -1):
                bad += 1
        state_ok = torch.equal(ks, ref_ks)
        lens_ok = kl[:, 0].tolist() == [p + n for p, n in case]
        print(f"dsa case {case}: tokens {N} selection mismatches {bad}, key state equal {state_ok}, lengths {lens_ok}")
        ok &= bad == 0 and state_ok and lens_ok
    return ok


def test_qmoe(experts="mxfp4", tokens=(1, 2, 8, 64, 700)):
    E, K, H, I = 512, 10, 768, 4096  # noqa: E741
    torch.manual_seed(2)
    # Realistic MXFP4 experts: random codes and per-block exponents around 2^-6.
    w1 = torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8)
    s1 = torch.randint(118, 124, (E, I, H // 32), dtype=torch.uint8)
    w2 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8)
    s2 = torch.randint(118, 124, (E, H, I // 32), dtype=torch.uint8)
    bias = (torch.randn(E) * 0.05).float()
    inits = []
    attrs = dict(
        k=K,
        activation_type="relu2",
        swiglu_limit=16.0,
        normalize_routing_weights=1,
        routing_type="sigmoid",
        routed_scaling_factor=3.16,
    )
    if experts == "mxfp4":
        from quant_utils import repack_mxfp4_for_qmoe

        r1, r2 = repack_mxfp4_for_qmoe(w1), repack_mxfp4_for_qmoe(w2)
        inits += [
            helper.make_tensor("w1", TensorProto.UINT8, r1.shape, r1.numpy().tobytes(), raw=True),
            helper.make_tensor("s1", TensorProto.FLOAT8E8M0, s1.shape, s1.numpy().tobytes(), raw=True),
            helper.make_tensor("w2", TensorProto.UINT8, r2.shape, r2.numpy().tobytes(), raw=True),
            helper.make_tensor("s2", TensorProto.FLOAT8E8M0, s2.shape, s2.numpy().tobytes(), raw=True),
            helper.make_tensor("g1", TensorProto.FLOAT, [E], np.ones(E, np.float32).tobytes(), raw=True),
            helper.make_tensor("g2", TensorProto.FLOAT, [E], np.ones(E, np.float32).tobytes(), raw=True),
        ]
        attrs.update(quant_type="fp4", expert_weight_bits=4, block_size=32)
        names = ["w1", "s1", "w2", "s2", "g1", "g2"]
        W1 = torch.stack([dequant_mxfp4(w1[e].cuda(), s1[e].cuda()) for e in range(E)])
        W2 = torch.stack([dequant_mxfp4(w2[e].cuda(), s2[e].cuda()) for e in range(E)])
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "python" / "py" / "models"))
        from quant_utils import dequantize_blockwise, quantize_blockwise
        from quantization.cuda_quantizer import _pack_weights_for_cuda_mixed_gemm

        def q(wp, sp):
            e_, n, kh = wp.shape
            k = kh * 2
            packs, scales, deq = [], [], []
            for e in range(e_):
                dense = dequant_mxfp4(wp[e].cuda(), sp[e].cuda(), torch.float32)
                p, s = quantize_blockwise(dense, 4, 32)
                deq.append(dequantize_blockwise(p, s, 4).bfloat16().cuda())
                pre = _pack_weights_for_cuda_mixed_gemm(p.reshape(n, -1).numpy(), n, k, 4, 80)
                packs.append(np.asarray(pre).view(np.uint8).reshape(k, n // 2))
                scales.append(s)
            return np.stack(packs), torch.stack(scales), torch.stack(deq)

        p1, sc1, W1 = q(w1, s1)
        p2, sc2, W2 = q(w2, s2)
        inits += [
            helper.make_tensor("w1", TensorProto.UINT8, p1.shape, p1.tobytes(), raw=True),
            helper.make_tensor(
                "s1", TensorProto.BFLOAT16, sc1.shape, sc1.view(torch.int16).numpy().tobytes(), raw=True
            ),
            helper.make_tensor("w2", TensorProto.UINT8, p2.shape, p2.tobytes(), raw=True),
            helper.make_tensor(
                "s2", TensorProto.BFLOAT16, sc2.shape, sc2.view(torch.int16).numpy().tobytes(), raw=True
            ),
        ]
        attrs.update(quant_type="int", expert_weight_bits=4, block_size=32, weights_prepacked=1)
        names = ["w1", "s1", "w2", "s2", "", ""]
    inits.append(helper.make_tensor("bias", TensorProto.FLOAT, [E], bias.numpy().tobytes(), raw=True))
    node = helper.make_node(
        "QMoE",
        [
            "x",
            "logits",
            names[0],
            names[1],
            "",
            names[2],
            names[3],
            "",
            "",
            "",
            "",
            "",
            "",
            "",
            "bias",
            names[4],
            names[5],
        ],
        ["y"],
        domain=MS,
        **attrs,
    )
    sess = session(
        helper.make_graph(
            [node],
            "g",
            [vi("x", TensorProto.BFLOAT16, ["n", H]), vi("logits", TensorProto.FLOAT, ["n", E])],
            [vi("y", TensorProto.BFLOAT16, ["n", H])],
            inits,
        )
    )
    ok = True
    for n in tokens:
        x = (torch.randn(n, H, device="cuda") * 2.0).bfloat16()
        logits = torch.randn(n, E, device="cuda") * 2.0
        y = torch.empty(n, H, dtype=torch.bfloat16, device="cuda")
        run(sess, {"x": x, "logits": logits}, {"y": y})
        p = torch.sigmoid(logits)
        ids = torch.sort(p + bias.cuda(), dim=-1, descending=True, stable=True).indices[:, :K]
        wts = p.gather(1, ids)
        wts = wts * (3.16 / wts.sum(-1, keepdim=True))
        ref = torch.zeros(n, H, device="cuda")
        for t in range(n):
            for j in range(K):
                e = int(ids[t, j])
                h = relu2_clamped(torch.matmul(x[t : t + 1], W1[e].t()))
                ref[t] += wts[t, j] * torch.matmul(h, W2[e].t())[0].float()
        rel = ((y.float() - ref).norm() / ref.norm()).item()
        plain = torch.zeros(n, H, device="cuda")  # what an unclamped squared ReLU would give
        for t in range(min(n, 4)):
            for j in range(K):
                e = int(ids[t, j])
                h = torch.square(torch.relu(torch.matmul(x[t : t + 1], W1[e].t()).float())).bfloat16()
                plain[t] += wts[t, j] * torch.matmul(h, W2[e].t())[0].float()
        rel_plain = ((plain[: min(n, 4)] - ref[: min(n, 4)]).norm() / ref[: min(n, 4)].norm()).item()
        print(f"qmoe {experts} tokens={n}: rel err {rel:.4e} (unclamped relu2 would be {rel_plain:.3e})")
        ok &= rel < 2e-2
    return ok


def test_moepacked_cptc(var=False, tokens=(1, 2, 8, 64, 700)):
    """MoEPacked CPTC_INT8 (fixed FC1/FC2 rates) or CPTC_INT8_VAR (per-expert rates) relu2 experts of checkpoint layer
    5 against the quantizer's own dequantized weights."""
    sys.path.insert(0, os.environ.get("CPTC_QUANT", "cptc_quant"))
    from cptc_nemochonk import zero_dead_channels
    from cptc_quant.bit_allocation import cptc_packed_type
    from cptc_quant.cuda_backend import CudaBackend
    from cptc_quant.quantize_linear import quantize_experts_batch_cptc, quantize_experts_var_cptc
    from pytorch_ref import Checkpoint

    E, K, H = 64, 10, 768
    ck = Checkpoint(Path(os.environ.get("NEMOCHONK_MODEL", "NemoChonk-Nano-95B-A7B-Preview")))

    def deq(e, n):
        return dequant_mxfp4(
            ck.get(f"layers.5.experts.{e}.{n}.weight").cuda(),
            ck.get(f"layers.5.experts.{e}.{n}.weight_scale").cuda(),
            torch.float32,
        )

    w1 = zero_dead_channels(torch.stack([deq(e, "w1") for e in range(E)]).transpose(1, 2).cpu().numpy())  # [E, H, I]
    w2 = zero_dead_channels(torch.stack([deq(e, "w2") for e in range(E)]).transpose(1, 2).cpu().numpy())  # [E, I, H]
    be = CudaBackend(0)
    if var:
        menu = [2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
        r1 = [menu[e % len(menu)] for e in range(E)]
        r2 = [menu[(e * 5 + 1) % len(menu)] for e in range(E)]
        g, q1, _, _ = quantize_experts_var_cptc(be, w1, None, r1)
        d, q2, _, _ = quantize_experts_var_cptc(be, w2, None, r2)
        t1 = t2 = 141
    else:
        r1, r2 = 3.0, 3.5
        parts1 = [quantize_experts_batch_cptc(be, w1[s : s + 32], None, r1) for s in range(0, E, 32)]
        parts2 = [quantize_experts_batch_cptc(be, w2[s : s + 32], None, r2) for s in range(0, E, 32)]
        g, q1 = np.concatenate([p[0] for p in parts1]), np.concatenate([p[1] for p in parts1])
        d, q2 = np.concatenate([p[0] for p in parts2]), np.concatenate([p[1] for p in parts2])
        t1, t2 = cptc_packed_type(r1), cptc_packed_type(r2)
    W1 = torch.from_numpy(q1).cuda().transpose(1, 2).bfloat16()  # [E, I, H]
    W2 = torch.from_numpy(q2).cuda().transpose(1, 2).bfloat16()  # [E, H, I]
    bias = (torch.randn(E) * 0.05).float()
    inits = [
        helper.make_tensor("gate", TensorProto.UINT8, g.shape, g.tobytes(), raw=True),
        helper.make_tensor("down", TensorProto.UINT8, d.shape, d.tobytes(), raw=True),
        helper.make_tensor("bias", TensorProto.FLOAT, [E], bias.numpy().tobytes(), raw=True),
    ]
    node = helper.make_node(
        "MoEPacked",
        ["x", "logits", "gate", "", "down", "", "", "", "bias"],
        ["y"],
        domain=MS,
        k=K,
        activation_type="relu2",
        relu2_softcap=16.0,
        routing_type="sigmoid",
        normalize_routing_weights=1,
        routed_scaling_factor=3.16,
        gate_type=t1,
        down_type=t2,
    )
    sess = session(
        helper.make_graph(
            [node],
            "g",
            [vi("x", TensorProto.BFLOAT16, ["n", H]), vi("logits", TensorProto.FLOAT, ["n", E])],
            [vi("y", TensorProto.BFLOAT16, ["n", H])],
            inits,
        )
    )
    ok = True
    for n in tokens:
        x = (torch.randn(n, H, device="cuda") * 2.0).bfloat16()
        logits = torch.randn(n, E, device="cuda") * 2.0
        y = torch.empty(n, H, dtype=torch.bfloat16, device="cuda")
        run(sess, {"x": x, "logits": logits}, {"y": y})
        p = torch.sigmoid(logits)
        ids = torch.sort(p + bias.cuda(), dim=-1, descending=True, stable=True).indices[:, :K]
        wts = p.gather(1, ids)
        wts = wts * (3.16 / wts.sum(-1, keepdim=True))
        ref = torch.zeros(n, H, device="cuda")
        for e in ids.unique().tolist():
            t, j = (ids == e).nonzero(as_tuple=True)
            h = relu2_clamped(torch.matmul(x[t], W1[e].t()))
            ref.index_add_(0, t, wts[t, j].unsqueeze(-1) * torch.matmul(h, W2[e].t()).float())
        rel = ((y.float() - ref).norm() / ref.norm()).item()
        print(f"moepacked cptc{'_var' if var else ''} tokens={n}: rel err {rel:.4e}")
        ok &= rel < 2e-2
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=["fp8", "dsa", "qmoe", "cptc", "cptc_var", "all"])
    ap.add_argument("--experts", default="mxfp4")
    args = ap.parse_args()
    results = {}
    if args.test in ("fp8", "all"):
        results["fp8"] = test_fp8()
    if args.test in ("dsa", "all"):
        results["dsa"] = test_dsa()
    if args.test in ("qmoe", "all"):
        results["qmoe"] = test_qmoe(args.experts)
    if args.test in ("cptc", "all"):
        results["cptc"] = test_moepacked_cptc(var=False)
    if args.test in ("cptc_var", "all"):
        results["cptc_var"] = test_moepacked_cptc(var=True)
    print(results)
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
