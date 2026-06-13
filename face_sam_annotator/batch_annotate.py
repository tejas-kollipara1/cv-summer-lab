"""
batch_annotate.py
-----------------
Run SAM face segmentation on all images in a folder without a UI.
Produces a single output/annotations.json in COCO format.

Usage:
    python batch_annotate.py --input_dir path/to/images --output_dir output
"""

import argparse
import os
import sys
import numpy as np
import torch
from PIL import Image
from pathlib import Path
from segment_anything import sam_model_registry, SamPredictor
from utils.face_detector import detect_faces
from utils.coco_exporter import COCOExporter

SAM_CHECKPOINT = "checkpoints/sam_vit_b_01ec64.pth"
SAM_MODEL_TYPE = "vit_b"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input_dir",  required=True, help="Folder of images")
    p.add_argument("--output_dir", default="output", help="Where to save annotations.json")
    p.add_argument("--checkpoint",  default=SAM_CHECKPOINT)
    p.add_argument("--model_type",  default=SAM_MODEL_TYPE)
    p.add_argument("--conf",        type=float, default=0.5, help="Face detector confidence")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading SAM ({args.model_type}) on {DEVICE}...")
    sam = sam_model_registry[args.model_type](checkpoint=args.checkpoint)
    sam.to(DEVICE)
    predictor = SamPredictor(sam)
    print("SAM loaded.\n")

    exporter = COCOExporter()

    image_paths = sorted([
        p for p in Path(args.input_dir).iterdir()
        if p.suffix.lower() in IMAGE_EXTS
    ])

    if not image_paths:
        print(f"No images found in {args.input_dir}")
        sys.exit(1)

    print(f"Found {len(image_paths)} image(s).\n")

    for img_path in image_paths:
        print(f"Processing: {img_path.name}")
        image = np.array(Image.open(img_path).convert("RGB"))
        h, w = image.shape[:2]

        image_id = exporter.add_image(
            file_name=img_path.name, width=w, height=h
        )

        boxes = detect_faces(image, conf_threshold=args.conf)
        if not boxes:
            print(f"  No faces detected — skipping.\n")
            continue

        print(f"  Detected {len(boxes)} face(s), running SAM...")
        predictor.set_image(image)

        for box in boxes:
            box_np = np.array(box, dtype=float)
            masks, scores, _ = predictor.predict(
                box=box_np,
                multimask_output=True,
            )
            best_mask = masks[np.argmax(scores)]
            exporter.add_annotation(image_id=image_id, mask=best_mask)

        print(f"  Done — {len(boxes)} annotation(s) added.\n")

    out_path = os.path.join(args.output_dir, "annotations.json")
    exporter.save(out_path)
    print(f"\nFinished. COCO JSON → {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
