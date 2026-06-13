import json
import numpy as np
from utils.mask_utils import mask_to_rle, mask_to_polygon, mask_to_bbox


class COCOExporter:
    def __init__(self):
        self._images = []
        self._annotations = []
        self._image_id_counter = 0
        self._ann_id_counter = 0
        self.categories = [
            {"id": 1, "name": "face", "supercategory": "person"}
        ]

    def add_image(self, file_name: str, width: int, height: int) -> int:
        self._image_id_counter += 1
        self._images.append({
            "id": self._image_id_counter,
            "file_name": file_name,
            "width": width,
            "height": height,
        })
        return self._image_id_counter

    def add_annotation(self, image_id: int, mask: np.ndarray) -> int:
        """
        Add a face annotation from a binary mask.
        Stores both RLE (segmentation) and polygon for compatibility.
        """
        self._ann_id_counter += 1
        bbox = mask_to_bbox(mask)
        area = int(mask.sum())
        segmentation = mask_to_polygon(mask)

        if not segmentation:
            # Fall back to RLE if polygon extraction fails
            rle = mask_to_rle(mask)
            segmentation = rle

        self._annotations.append({
            "id": self._ann_id_counter,
            "image_id": image_id,
            "category_id": 1,
            "segmentation": segmentation,
            "area": area,
            "bbox": bbox,
            "iscrowd": 0,
        })
        return self._ann_id_counter

    def to_dict(self) -> dict:
        return {
            "info": {
                "description": "Face segmentation annotations",
                "version": "1.0",
            },
            "licenses": [],
            "images": self._images,
            "annotations": self._annotations,
            "categories": self.categories,
        }

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        print(f"COCO JSON saved to: {path}")
        print(f"  Images     : {len(self._images)}")
        print(f"  Annotations: {len(self._annotations)}")

    def reset_annotations(self):
        """Clear annotations (but keep images) after export."""
        self._annotations = []
        self._ann_id_counter = 0
