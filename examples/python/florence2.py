# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

import argparse
import json
import re
from pathlib import Path

import onnxruntime_genai as og
from common import register_ep
from PIL import Image


def parse_regions(text, width, height, coordinate_count):
    location = r"<loc_(\d{1,3})>"
    regions = []
    label = ""
    label_end = 0
    for match in re.finditer(rf"(?:{location})+", text):
        prefix = text[label_end : match.start()]
        label_end = match.end()
        if coordinate_count == 8:
            prefix = re.sub(r"</?(?:s|ocr)>|<pad>|<sep>", "", prefix)
            label = prefix.strip()
        else:
            box_label = re.search(r"([^<>]+)$", prefix)
            if box_label:
                label = box_label[1].strip()
        bins = [int(value) for value in re.findall(location, match[0])]
        for start in range(0, len(bins) - coordinate_count + 1, coordinate_count):
            coordinates = [
                (value + 0.5) * (width if index % 2 == 0 else height) / 1000
                for index, value in enumerate(bins[start : start + coordinate_count])
            ]
            regions.append({"label": label, "quad" if coordinate_count == 8 else "box": coordinates})
    return regions


def main():
    parser = argparse.ArgumentParser(description="Run Florence-2 captioning, detection, OCR, or grounding.")
    parser.add_argument("-m", "--model", required=True, help="Exported Florence-2 package")
    parser.add_argument("-i", "--image", required=True)
    parser.add_argument("-t", "--task", default="<CAPTION>", help="Florence task tag, optionally followed by text")
    parser.add_argument("--max-length", type=int, default=128, help="Decoder length including the two-token seed")
    parser.add_argument("--ep-path", help="Path to the CUDA EP plugin library for a CUDA package")
    args = parser.parse_args()

    register_ep("CUDAExecutionProvider" if args.ep_path else "follow_config", args.ep_path, False)
    model = og.Model(args.model)
    eos = json.loads(Path(args.model, "genai_config.json").read_text(encoding="utf-8"))["model"]["eos_token_id"]
    eos_ids = eos if isinstance(eos, list) else [eos]
    processor = model.create_multimodal_processor()
    inputs = processor(args.task, images=og.Images.open(args.image))
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=args.max_length)
    generator = og.Generator(model, params)
    generator.set_inputs(inputs)
    seed_length = generator.get_sequence(0).size
    while not generator.is_done():
        generator.generate_next_token()

    tokens = generator.get_sequence(0)[seed_length:]
    text = processor.decode(tokens[:-1] if tokens.size and tokens[-1] in eos_ids else tokens)
    print(text)
    task = args.task.partition(">")[0] + ">"
    if task in ("<OD>", "<DENSE_REGION_CAPTION>", "<CAPTION_TO_PHRASE_GROUNDING>", "<OCR_WITH_REGION>"):
        with Image.open(args.image) as image:
            regions = parse_regions(text, *image.size, 8 if task == "<OCR_WITH_REGION>" else 4)
        print(json.dumps(regions, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
