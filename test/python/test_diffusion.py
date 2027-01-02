# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import importlib
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest


@pytest.fixture(scope="module")
def cuda_plugin():
    plugin = os.environ.get("ORTGENAI_TEST_CUDA_PLUGIN")
    if not plugin:
        if any(
            os.environ.get(f"ORTGENAI_REQUIRE_{model}_CUDA") == "1" for model in ("KLEIN", "KLEIN_EDIT", "DEV", "FLUX3")
        ):
            pytest.fail("Set ORTGENAI_TEST_CUDA_PLUGIN for required CUDA diffusion tests.")
        pytest.skip("Set ORTGENAI_TEST_CUDA_PLUGIN for CUDA diffusion tests.")
    og = importlib.import_module("onnxruntime_genai")

    # Pytest can retain fixture values until after teardown. Keep the plugin registered
    # until process shutdown so it outlives every session, including on failure.
    og.register_execution_provider_library("CUDA.Diffusion.Tests", plugin)
    return og


@pytest.fixture(scope="module", params=[False, True], ids=["fp32", "fp16"])
def sd15(request, cuda_plugin):
    fp16 = request.param
    package_var = "ORTGENAI_TEST_SD15_FP16_PACKAGE" if fp16 else "ORTGENAI_TEST_SD15_CUDA_PACKAGE"
    package = os.environ.get(package_var)
    if not package:
        pytest.skip(f"Set {package_var} for CUDA diffusion tests.")
    return cuda_plugin, cuda_plugin.Model(cuda_plugin.Config(package)), fp16


def test_diffusion_disables_cuda_graph_and_rejects_text_engine(cuda_plugin):
    package = os.environ.get("ORTGENAI_TEST_SD15_FP16_PACKAGE")
    if not package:
        pytest.skip("Set ORTGENAI_TEST_SD15_FP16_PACKAGE for CUDA diffusion tests.")
    config = cuda_plugin.Config(package)
    config.overlay(
        '{"diffusion":{"session_options":{"enable_cuda_graph":"1","ep.cuda.enable_cuda_graph":"1",'
        '"provider_options":[{"cuda":{"enable_cuda_graph":"1"}}]}}}'
    )
    model = cuda_plugin.Model(config)
    with pytest.raises((ValueError, RuntimeError), match="do not support the text generation engine"):
        cuda_plugin.Engine(model)
    assert cuda_plugin.Diffuser(model).generate("A stone bridge", width=256, height=256, steps=2).width == 256


def test_klein_uses_shared_diffuser_api(cuda_plugin):
    package = os.environ.get("ORTGENAI_TEST_KLEIN_CUDA_PACKAGE")
    if not package:
        if os.environ.get("ORTGENAI_REQUIRE_KLEIN_CUDA") == "1":
            pytest.fail("Set ORTGENAI_TEST_KLEIN_CUDA_PACKAGE for CUDA Klein tests.")
        pytest.skip("Set ORTGENAI_TEST_KLEIN_CUDA_PACKAGE for CUDA Klein tests.")
    diffuser = cuda_plugin.Diffuser(cuda_plugin.Model(cuda_plugin.Config(package)))
    request = dict(prompt="A stone bridge at dawn", width=256, height=256, seed=0)

    def cancel_after_step(completed, total, preview):
        assert (completed, total, preview) == (1, 4, None)
        return False

    with pytest.raises(RuntimeError, match="cancelled"):
        diffuser.generate(**request, on_progress=cancel_after_step)
    with pytest.raises((ValueError, RuntimeError), match="requires four steps"):
        diffuser.generate(**request, guidance_scale=7.5)
    image = diffuser.generate(**request)
    assert image.pixels.shape == (256, 256, 3)
    assert image.seed == 0
    with pytest.raises(RuntimeError, match="no image checker"):
        diffuser.check(image)


def test_klein_edit_uses_shared_diffuser_api(cuda_plugin):
    package = os.environ.get("ORTGENAI_TEST_KLEIN_EDIT_CUDA_PACKAGE")
    if not package:
        message = "Set ORTGENAI_TEST_KLEIN_EDIT_CUDA_PACKAGE for CUDA Klein editing tests."
        if os.environ.get("ORTGENAI_REQUIRE_KLEIN_EDIT_CUDA") == "1":
            pytest.fail(message)
        pytest.skip(message)
    diffuser = cuda_plugin.Diffuser(cuda_plugin.Model(cuda_plugin.Config(package)))
    reference = np.full((256, 320, 3), [198, 51, 93], dtype=np.uint8)
    request = dict(prompt="Turn the image blue", seed=0)
    for invalid in (reference.astype(np.float32), reference[..., 0], reference[:, ::-1]):
        with pytest.raises(ValueError, match="C-contiguous uint8 NumPy array"):
            diffuser.generate(**request, reference_image=invalid)
    with pytest.raises((ValueError, RuntimeError), match="Reference image dimensions"):
        diffuser.generate(**request, reference_image=reference[:, :319].copy())
    image = diffuser.generate(**request, reference_image=reference)
    assert image.pixels.shape == reference.shape
    assert image.seed == 0
    text_only = diffuser.generate(**request, width=320, height=256)
    assert not np.array_equal(image.pixels, text_only.pixels)


def test_dev_uses_shared_diffuser_api(cuda_plugin):
    package = os.environ.get("ORTGENAI_TEST_DEV_CUDA_PACKAGE")
    if not package:
        message = "Set ORTGENAI_TEST_DEV_CUDA_PACKAGE for CUDA dev tests."
        if os.environ.get("ORTGENAI_REQUIRE_DEV_CUDA") == "1":
            pytest.fail(message)
        pytest.skip(message)
    diffuser = cuda_plugin.Diffuser(cuda_plugin.Model(cuda_plugin.Config(package)))
    request = dict(prompt="Un pont de pierre \u00e0 l'aube [IMG]", width=256, height=256, seed=0)

    def cancel_after_step(completed, total, preview):
        assert (completed, total, preview) == (1, 50, None)
        return False

    with pytest.raises(RuntimeError, match="cancelled"):
        diffuser.generate(**request, on_progress=cancel_after_step)
    with pytest.raises((ValueError, RuntimeError), match="no negative prompt"):
        diffuser.generate(**request, negative_prompt="fog")
    image = diffuser.generate(**request, steps=2, guidance_scale=0.0)
    pixels = image.pixels
    assert image.seed == 0
    with pytest.raises(RuntimeError, match="no image checker"):
        diffuser.check(image)
    del image, diffuser
    assert pixels.shape == (256, 256, 3)
    assert pixels.dtype == np.uint8 and not pixels.flags.writeable


def test_flux3_image_klein_uses_shared_diffuser_api(cuda_plugin):
    package = os.environ.get("ORTGENAI_TEST_FLUX3_CUDA_PACKAGE")
    if not package:
        message = "Set ORTGENAI_TEST_FLUX3_CUDA_PACKAGE for CUDA FLUX.3 Image Klein tests."
        if os.environ.get("ORTGENAI_REQUIRE_FLUX3_CUDA") == "1":
            pytest.fail(message)
        pytest.skip(message)
    diffuser = cuda_plugin.Diffuser(cuda_plugin.Model(cuda_plugin.Config(package)))
    request = dict(prompt="\nAmber sunlight falls on a stone bridge over a still river.", seed=0)

    def cancel_after_step(completed, total, preview):
        assert (completed, total, preview) == (1, 16, None)
        return False

    with pytest.raises(RuntimeError, match="cancelled"):
        diffuser.generate(**request, width=256, height=256, on_progress=cancel_after_step)
    for options in ({"negative_prompt": "fog"}, {"guidance_scale": 3.5}):
        with pytest.raises((ValueError, RuntimeError), match="no classifier-free guidance"):
            diffuser.generate(**request, **options)
    image = diffuser.generate(**request, steps=2)
    assert image.seed == 0
    assert image.pixels.shape == (1024, 1024, 3)
    assert image.pixels.dtype == np.uint8 and not image.pixels.flags.writeable
    with pytest.raises(RuntimeError, match="no image checker"):
        diffuser.check(image)


def test_preview_preserves_final_image_and_owns_pixels(sd15):
    og, model, fp16 = sd15
    diffuser = og.Diffuser(model)
    request = dict(prompt="A stone bridge at dawn", width=256, height=256, steps=2, seed=0)
    baseline = diffuser.generate(**request)
    snapshots = []
    counts = []

    def progress(done, total, preview):
        counts.append((done, total))
        if preview is not None:
            snapshots.append(preview.pixels)

    image = diffuser.generate(**request, on_progress=progress, preview_interval=1)
    if fp16:
        # CUDA fused GroupNorm is nondeterministic even with previews disabled.
        delta = image.pixels.astype(np.float32) - baseline.pixels
        assert np.mean(np.abs(delta)) <= 2.5
        assert np.mean(delta**2) <= 255**2 / 10**3.6
    else:
        np.testing.assert_array_equal(image.pixels, baseline.pixels)
    assert counts == [(1, 3), (2, 3), (3, 3)]
    assert len(snapshots) == 2
    assert image.seed == 0
    assert isinstance(diffuser.check(image), bool)
    pixels = image.pixels
    expected_pixels = pixels.copy()
    del image, diffuser
    assert pixels.shape == (256, 256, 3)
    assert pixels.dtype == np.uint8
    assert not pixels.flags.writeable
    assert not snapshots[0].flags.writeable
    np.testing.assert_array_equal(pixels, expected_pixels)


def test_callback_exception_does_not_poison_diffuser(sd15):
    og, model, _ = sd15
    diffuser = og.Diffuser(model)

    class CallbackError(Exception):
        pass

    def broken_callback(*_args):
        raise CallbackError("progress failed")

    request = dict(prompt="A stone bridge at dawn", width=256, height=256, steps=2, seed=0)
    with pytest.raises(CallbackError, match="progress failed"):
        diffuser.generate(**request, on_progress=broken_callback)
    with pytest.raises(RuntimeError, match="cancelled"):
        diffuser.generate(**request, is_cancelled=lambda: True)
    assert diffuser.generate(**request).pixels.shape == (256, 256, 3)


@pytest.fixture
def package_without_checker(tmp_path):
    package = os.environ.get("ORTGENAI_TEST_SD15_FP16_PACKAGE")
    if not package:
        pytest.skip("Set ORTGENAI_TEST_SD15_FP16_PACKAGE for checker recovery testing.")

    with TemporaryDirectory(dir=tmp_path) as directory:
        target = Path(directory)
        shutil.copytree(package, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns("safety_checker*"))
        yield Path(package), target


def test_checker_can_retry_initialization(cuda_plugin, package_without_checker):
    source, target = package_without_checker
    (target / "tokenizer" / "html_entities.json").unlink(missing_ok=True)
    model = cuda_plugin.Model(cuda_plugin.Config(str(target)))
    diffuser = cuda_plugin.Diffuser(model)
    image = diffuser.generate("A spring garden", width=256, height=256, steps=2, seed=7)
    pixels = image.pixels.copy()

    with pytest.raises(RuntimeError, match="no image checker"):
        diffuser.check(image)
    (target / "safety_checker.onnx").write_bytes(b"not an ONNX graph")
    with pytest.raises(RuntimeError) as error:
        diffuser.check(image)
    assert "no image checker" not in str(error.value)

    for path in source.glob("safety_checker*"):
        shutil.copyfile(path, target / path.name)
    assert isinstance(diffuser.check(image), bool)
    np.testing.assert_array_equal(image.pixels, pixels)


@pytest.mark.parametrize("checker", [False, True], ids=["component", "checker"])
def test_non_tensor_ports_are_rejected(cuda_plugin, package_without_checker, checker):
    onnx = pytest.importorskip("onnx")
    _, target = package_without_checker
    h, t = onnx.helper, onnx.TensorProto
    input_name = "pixel_values" if checker else "input_ids"
    output_name = "has_nsfw_concepts" if checker else "last_hidden_state"
    filename = "safety_checker.onnx" if checker else "text_encoder.onnx"
    graph = h.make_graph(
        [h.make_node("SequenceConstruct", [input_name], [output_name])],
        "non_tensor_output",
        [h.make_tensor_value_info(input_name, t.FLOAT if checker else t.INT64, [1])],
        [h.make_tensor_sequence_value_info(output_name, t.FLOAT if checker else t.INT64, [1])],
    )
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 18)], ir_version=10), target / filename)
    if checker:
        diffuser = cuda_plugin.Diffuser(cuda_plugin.Model(cuda_plugin.Config(str(target))))
        image = diffuser.generate("A garden", width=256, height=256, steps=2, seed=7)
        with pytest.raises((ValueError, RuntimeError), match="requires tensor inputs and outputs"):
            diffuser.check(image)
    else:
        with pytest.raises((ValueError, RuntimeError), match="port must be a tensor: last_hidden_state"):
            cuda_plugin.Model(cuda_plugin.Config(str(target)))
