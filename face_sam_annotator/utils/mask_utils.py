import numpy as np
import cv2
from pycocotools import mask as coco_mask_util


def mask_to_rle(binary_mask: np.ndarray) -> dict:
    """Convert a binary mask (H,W bool) to COCO RLE format."""
    fortran_mask = np.asfortranarray(binary_mask.astype(np.uint8))
    rle = coco_mask_util.encode(fortran_mask)
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def mask_to_polygon(binary_mask: np.ndarray) -> list:
    """
    Convert a binary mask to a list of COCO polygon segmentations.
    Returns list of [x1,y1,x2,y2,...] flattened contours.
    """
    contours, _ = cv2.findContours(
        binary_mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    polygons = []
    for contour in contours:
        if contour.size >= 6:  # need at least 3 points
            poly = contour.flatten().tolist()
            polygons.append(poly)
    return polygons


def mask_to_bbox(binary_mask: np.ndarray) -> list:
    """Return [x, y, width, height] bounding box from mask."""
    rows = np.any(binary_mask, axis=1)
    cols = np.any(binary_mask, axis=0)
    if not rows.any():
        return [0, 0, 0, 0]
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]
    return [int(cmin), int(rmin), int(cmax - cmin + 1), int(rmax - rmin + 1)]


def overlay_masks(image_rgb: np.ndarray, masks: list, colors: list, selected_idx=None) -> np.ndarray:
    """
    Draw semi-transparent colored masks on image.
    Highlights selected mask with a bright border.
    """
    vis = image_rgb.copy()
    for i, entry in enumerate(masks):
        mask = entry["mask"]
        color = colors[i % len(colors)]
        overlay = vis.copy()
        overlay[mask] = (
            vis[mask] * 0.45 + np.array(color) * 0.55
        ).astype(np.uint8)
        vis = overlay

        # Draw contour
        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        border_color = (255, 255, 0) if i == selected_idx else color
        thickness = 3 if i == selected_idx else 1
        cv2.drawContours(vis, contours, -1, border_color, thickness)

        # Label
        if contours:
            M = cv2.moments(contours[0])
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.putText(
                    vis, entry["label"],
                    (cx - 20, cy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 255), 2, cv2.LINE_AA,
                )
    return vis
