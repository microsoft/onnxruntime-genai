# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.
"""
Kokoro text-to-speech

  python kokoro-tts.py --model_path <model_dir> --text "Hello world." --output hello.wav

The multimodal processor converts the text to Kokoro phoneme IDs, and the generator
synthesizes them in one pass. The audio is 24 kHz mono signed 16-bit PCM, written here
to a WAV file.
"""

import argparse
import time
import wave

import onnxruntime_genai as og
from common import register_ep

SAMPLE_RATE = 24000


def run(args: argparse.Namespace) -> None:
    print("Loading model...")
    register_ep(args.execution_provider, "", False)
    config = og.Config(args.model_path)
    if args.execution_provider != "follow_config":
        config.clear_providers()
        if args.execution_provider != "cpu":
            print(f"Setting model to {args.execution_provider}")
            config.append_provider(args.execution_provider)
    model = og.Model(config)
    processor = model.create_multimodal_processor()

    start = time.perf_counter()
    inputs = processor(args.text)
    generator = og.Generator(model, og.GeneratorParams(model))
    if args.voice:
        generator.set_runtime_option("voice", args.voice)
    generator.set_runtime_option("speed", str(args.speed))
    generator.set_inputs(inputs)
    while not generator.is_done():
        generator.generate_next_token()
    audio = generator.get_output("audio")
    elapsed = time.perf_counter() - start

    with wave.open(args.output, "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(SAMPLE_RATE)
        output.writeframes(audio.astype("<i2").tobytes())

    seconds = audio.size / SAMPLE_RATE
    rtfx = seconds / elapsed if elapsed > 0 else float("inf")
    print(f"Wrote {args.output}: {seconds:.2f}s of audio in {elapsed:.2f}s (RTFx {rtfx:.2f}x)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-m", "--model_path", type=str, required=True, help="Path to the Kokoro model directory")
    parser.add_argument("-t", "--text", type=str, required=True, help="Text to synthesize")
    parser.add_argument("-o", "--output", type=str, default="kokoro.wav", help="Output WAV file")
    parser.add_argument("-v", "--voice", type=str, default="", help="Voice ID. Defaults to the model's default voice")
    parser.add_argument("-s", "--speed", type=float, default=1.0, help="Speaking rate from 0.25 to 4.0")
    parser.add_argument(
        "-e",
        "--execution_provider",
        type=str,
        required=False,
        default="follow_config",
        choices=["cpu", "cuda", "follow_config"],
        help="Execution provider. Defaults to follow_config.",
    )
    run(parser.parse_args())
