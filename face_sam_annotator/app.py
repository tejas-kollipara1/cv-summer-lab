import gradio as gr
import numpy as np
import cv2
import os
import torch
import zipfile
import tempfile
import glob
from PIL import Image, ImageDraw
from segment_anything import sam_model_registry, SamPredictor
from utils.face_detector import detect_faces
from utils.mask_utils import overlay_masks
from utils.coco_exporter import COCOExporter

# ─── Config ───────────────────────────────────────────────────────────────────
SAM_CHECKPOINT = "checkpoints/sam_vit_b_01ec64.pth"
SAM_MODEL_TYPE = "vit_b"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"Loading SAM ({SAM_MODEL_TYPE}) on {DEVICE}...")
sam = sam_model_registry[SAM_MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
sam.to(DEVICE)
predictor = SamPredictor(sam)
print("SAM loaded.")

# ─── Session ──────────────────────────────────────────────────────────────────
session = {
    "image": None,
    "masks": [],
    "selected_idx": None,
    "coco": COCOExporter(),
    "image_id": None,
    
    # Batch / ZIP fields
    "image_path": None,
    "zip_images": [],
    "zip_cache": {},      # paths -> {"masks": [...], "skipped": bool, "width": w, "height": h, "filename": name}
    "current_img_index": 0,
    "temp_dir": None,
}

COLORS = [
    (255, 100, 100), (100, 200, 100), (100, 150, 255),
    (255, 200, 50),  (200, 100, 255), (50, 220, 220),
    (255, 140, 0),   (180, 255, 100), (255, 100, 200),
]
COLOR_NAMES = ["Red", "Green", "Blue", "Yellow", "Purple", "Cyan", "Orange", "Lime", "Pink"]

# ─── Helpers ──────────────────────────────────────────────────────────────────

def render():
    img = session["image"]
    if img is None:
        return None
    return Image.fromarray(overlay_masks(img.copy(), session["masks"], COLORS, session["selected_idx"]))


def mask_choices():
    return [f"{COLOR_NAMES[i % len(COLOR_NAMES)]} — {m['label']}" for i, m in enumerate(session["masks"])]


def run_sam_boxes(image, boxes):
    predictor.set_image(image)
    out = []
    for box in boxes:
        masks, scores, _ = predictor.predict(box=np.array(box, dtype=float), multimask_output=True)
        out.append(masks[np.argmax(scores)])
    return out


def drawn_strokes_to_mask(editor_value, orig_shape):
    """
    Extract a binary mask from the ImageEditor's drawn layer.
    The drawn layer (white strokes on black) tells us the region the user painted.
    """
    if editor_value is None:
        return None
    # Gradio ImageEditor returns dict with 'background', 'layers', 'composite'
    layers = editor_value.get("layers", [])
    if not layers:
        return None
    # Use the first layer (user drawing)
    layer = layers[0]
    if layer is None:
        return None
    if isinstance(layer, np.ndarray):
        arr = layer if layer.shape[2] == 4 else np.dstack([layer, np.full(layer.shape[:2], 255, dtype=np.uint8)])
    else:
        arr = np.array(layer.convert("RGBA"))
    # Any pixel with non-zero alpha = user painted there
    drawn_mask = arr[:, :, 3] > 10
    if not drawn_mask.any():
        return None
    # Resize to original image size if needed
    h, w = orig_shape[:2]
    if drawn_mask.shape != (h, w):
        drawn_mask = cv2.resize(drawn_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    return drawn_mask


def get_batch_status_text():
    if not session.get("zip_images"):
        return "**Batch Status:** No batch loaded"
    total = len(session["zip_images"])
    idx = session["current_img_index"]
    annotated = sum(1 for data in session["zip_cache"].values() if not data.get("skipped", True) and len(data.get("masks", [])) > 0)
    current_faces = len(session["masks"])
    return f"**Batch Status:** Image {idx + 1}/{total} | {current_faces} faces | {annotated} images annotated so far"

# ─── File UI Logic ────────────────────────────────────────────────────────────

def execute_load_image_from_path(path):
    img = np.array(Image.open(path).convert("RGB"))
    h, w = img.shape[:2]
    filename = os.path.basename(path)
    session.update({"image": img, "image_path": path, "masks": [], "selected_idx": None})
    
    if path in session.get("zip_cache", {}):
        data = session["zip_cache"][path]
        session["masks"] = list(data.get("masks", []))
        skip_msg = "(Skipped)" if data.get('skipped', False) else ""
        status_msg = f"Loaded from cache: {filename} ({w}x{h}) {skip_msg}"
    else:
        # Auto-segment
        boxes = detect_faces(img)
        if boxes:
            new_masks = run_sam_boxes(img, boxes)
            session["masks"] = [
                {"mask": m, "label": f"face_{i+1}", "box": boxes[i], "points": [], "point_labels": []}
                for i, m in enumerate(new_masks)
            ]
            status_msg = f"Auto-loaded: {filename} | {len(new_masks)} faces segmented."
        else:
            session["masks"] = []
            status_msg = f"Auto-loaded: {filename} | No faces detected."
            
    session["selected_idx"] = None
    ch = mask_choices()
    pil = render()
    
    # Outputs: [result_img, editor, status, mask_select, batch_status]
    return pil, pil, status_msg, gr.update(choices=ch, value=None), get_batch_status_text()


def load_image(file):
    if file is None:
        return None, None, "No image uploaded.", gr.update(choices=[], value=None), get_batch_status_text()
    session["zip_images"] = []
    session["zip_cache"] = {}
    session["current_img_index"] = 0
    return execute_load_image_from_path(file.name)


def upload_zip(file):
    if file is None:
        return None, None, "No ZIP uploaded.", gr.update(choices=[], value=None), get_batch_status_text()
        
    if session.get("temp_dir") is not None:
        session["temp_dir"].cleanup()
        
    temp_dir = tempfile.TemporaryDirectory()
    session["temp_dir"] = temp_dir
    
    try:
        with zipfile.ZipFile(file.name, 'r') as zip_ref:
            zip_ref.extractall(temp_dir.name)
    except Exception as e:
        return None, None, f"Failed to extract ZIP: {e}", gr.update(choices=[], value=None), get_batch_status_text()
        
    valid_exts = {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}
    images = []
    for root, _, files in os.walk(temp_dir.name):
        for f in files:
            if os.path.splitext(f)[1].lower() in valid_exts:
                if not f.startswith('._') and not f.startswith('.DS_Store'):
                    images.append(os.path.join(root, f))
    
    images.sort()
    
    if not images:
        return None, None, "No valid images found in ZIP.", gr.update(choices=[], value=None), get_batch_status_text()
        
    session["zip_images"] = images
    session["current_img_index"] = 0
    session["zip_cache"] = {}
    
    return execute_load_image_from_path(images[0])

# ─── State Logic ──────────────────────────────────────────────────────────────

def cache_current_image(skipped=False):
    path = session.get("image_path")
    if not path: return
    h, w = session["image"].shape[:2]
    session["zip_cache"][path] = {
        "masks": list(session["masks"]),
        "skipped": skipped,
        "width": w, "height": h, "filename": os.path.basename(path)
    }

def sync_to_coco():
    """Aggregates all cached masks into the COCOExporter fresh to avoid duplicates."""
    if session.get("zip_images"):
        cache_current_image(skipped=False)
    
    session["coco"] = COCOExporter()
    annotated_count = 0
    if session.get("zip_images"):
        for path in session["zip_images"]:
            if path in session["zip_cache"]:
                data = session["zip_cache"][path]
                if not data["skipped"] and len(data["masks"]) > 0:
                    img_id = session["coco"].add_image(data["filename"], data["width"], data["height"])
                    for m in data["masks"]:
                        session["coco"].add_annotation(img_id, m["mask"])
                    annotated_count += 1
    elif session.get("image_path"): # single image
        img_id = session["coco"].add_image(os.path.basename(session["image_path"]), session["image"].shape[1], session["image"].shape[0])
        for m in session["masks"]:
            session["coco"].add_annotation(img_id, m["mask"])
        annotated_count = 1
    return annotated_count

def navigate_action(action):
    # action in ['prev', 'next', 'skip']
    if not session.get("zip_images"):
        return render(), render(), "No batch loaded.", gr.update(), get_batch_status_text()
        
    cache_current_image(skipped=(action == 'skip'))
    
    idx = session["current_img_index"]
    
    if action == 'prev':
        if idx > 0: idx -= 1
        else: return render(), render(), "Already at first image.", gr.update(), get_batch_status_text()
    elif action in ['next', 'skip']:
        if idx < len(session["zip_images"]) - 1: idx += 1
        else: return render(), render(), f"Reached the end.", gr.update(), get_batch_status_text()
        
    session["current_img_index"] = idx
    return execute_load_image_from_path(session["zip_images"][idx])

def nav_prev(*args): return navigate_action('prev')
def nav_next(*args): return navigate_action('next')
def nav_skip(*args): return navigate_action('skip')

def export_coco(*args):
    annotated = sync_to_coco()
    if annotated == 0:
        return "Nothing to export."
        
    out_path = os.path.join(OUTPUT_DIR, "annotations.json")
    session["coco"].save(out_path)
    session["coco"].reset_annotations()
    return f"✓ Saved {annotated} aggregated image(s) → {os.path.abspath(out_path)}. Annotations reset."

def save_all_action(*args):
    annotated = sync_to_coco()
    if annotated == 0:
        return "Nothing to export."
        
    out_path = os.path.join(OUTPUT_DIR, "annotations.json")
    session["coco"].save(out_path)
    return f"✓ Batch Saved {annotated} image(s) → {os.path.abspath(out_path)}"


# ─── Mask Tools Handlers ──────────────────────────────────────────────────────

def auto_segment(_):
    img = session["image"]
    if img is None:
        return None, None, "Upload an image first.", gr.update()
    boxes = detect_faces(img)
    if not boxes:
        return render(), render(), "No faces detected. Use Manual Box below.", gr.update()
    new_masks = run_sam_boxes(img, boxes)
    session["masks"] = [
        {"mask": m, "label": f"face_{i+1}", "box": boxes[i], "points": [], "point_labels": []}
        for i, m in enumerate(new_masks)
    ]
    session["selected_idx"] = None
    ch = mask_choices()
    pil = render()
    return pil, pil, f"{len(new_masks)} face(s) segmented. Pick one from the dropdown to edit.", gr.update(choices=ch, value=None)

def select_mask(choice):
    if not choice:
        session["selected_idx"] = None
        pil = render()
        return pil, pil, "No mask selected."
    idx = mask_choices().index(choice)
    session["selected_idx"] = idx
    pil = render()
    return pil, pil, f"Selected: {choice}. Paint over the area you want to add or remove, then click the button."

def apply_add(editor_value):
    """Add the painted region to the selected mask."""
    idx = session["selected_idx"]
    img = session["image"]
    if idx is None or img is None:
        return render(), render(), "Select a mask from the dropdown first."
    drawn = drawn_strokes_to_mask(editor_value, img.shape)
    if drawn is None:
        return render(), render(), "Nothing drawn — paint over the region you want to ADD, then click."
    session["masks"][idx]["mask"] = session["masks"][idx]["mask"] | drawn
    pil = render()
    return pil, pil, f"✓ Added painted region to {session['masks'][idx]['label']}. Paint again or pick another mask."

def apply_remove(editor_value):
    """Remove the painted region from the selected mask."""
    idx = session["selected_idx"]
    img = session["image"]
    if idx is None or img is None:
        return render(), render(), "Select a mask from the dropdown first."
    drawn = drawn_strokes_to_mask(editor_value, img.shape)
    if drawn is None:
        return render(), render(), "Nothing drawn — paint over the region you want to REMOVE, then click."
    session["masks"][idx]["mask"] = session["masks"][idx]["mask"] & ~drawn
    pil = render()
    return pil, pil, f"✓ Removed painted region from {session['masks'][idx]['label']}. Paint again or pick another mask."

def create_mask_from_paint(editor_value):
    img = session["image"]
    if img is None:
        return render(), render(), "Upload an image first.", gr.update()
    drawn = drawn_strokes_to_mask(editor_value, img.shape)
    if drawn is None:
        return render(), render(), "Nothing drawn — paint over a new face, then click Create.", gr.update()
    
    idx = len(session["masks"])
    label = f"face_{idx+1}"
    session["masks"].append({"mask": drawn, "label": label, "box": None, "points": [], "point_labels": []})
    session["selected_idx"] = idx
    
    ch = mask_choices()
    pil = render()
    return pil, pil, f"✓ Created new mask '{label}' from painted region.", gr.update(choices=ch, value=ch[idx])


def delete_selected(_):
    idx = session["selected_idx"]
    if idx is None:
        return render(), render(), "No mask selected.", gr.update()
    label = session["masks"][idx]["label"]
    session["masks"].pop(idx)
    session["selected_idx"] = None
    ch = mask_choices()
    pil = render()
    return pil, pil, f"Deleted {label}.", gr.update(choices=ch, value=None)

def segment_from_box(x1, y1, x2, y2):
    img = session["image"]
    if img is None:
        return None, None, "Upload an image first.", gr.update()
    if any(v is None for v in [x1, y1, x2, y2]):
        return render(), render(), "Enter all four coordinates.", gr.update()
    box = [float(x1), float(y1), float(x2), float(y2)]
    new_masks = run_sam_boxes(img, [box])
    idx = len(session["masks"])
    session["masks"].append({"mask": new_masks[0], "label": f"face_{idx+1}", "box": box, "points": [], "point_labels": []})
    session["selected_idx"] = idx
    ch = mask_choices()
    pil = render()
    return pil, pil, f"Segmented face_{idx+1}.", gr.update(choices=ch, value=ch[idx])


# ─── UI ───────────────────────────────────────────────────────────────────────

with gr.Blocks(title="Face SAM Annotator") as demo:
    gr.Markdown("## Face SAM Annotator")
    gr.Markdown("**Workflow:** Upload → Auto-segment → Pick mask from dropdown → Paint region → Add or Remove → Export")

    with gr.Row():
        with gr.Column(scale=2):
            gr.Markdown("#### Result")
            result_img = gr.Image(label="Segmentation result", interactive=False, height=420)
        with gr.Column(scale=2):
            gr.Markdown("#### Paint to edit  *(brush over the area, then click Add or Remove)*")
            brush_size = gr.Slider(label="Brush size", minimum=1, maximum=100, value=20, step=1)
            editor = gr.ImageEditor(
                label="Paint here",
                height=420,
                brush=gr.Brush(colors=["#ff0000"], color_mode="fixed", default_size=20),
                layers=False,
                eraser=gr.Eraser(default_size=20),
            )
            brush_size.change(
                fn=lambda s: gr.update(brush=gr.Brush(colors=["#ff0000"], color_mode="fixed", default_size=s), eraser=gr.Eraser(default_size=s)),
                inputs=brush_size,
                outputs=editor,
            )
        with gr.Column(scale=1):
            status      = gr.Textbox(label="Status", lines=5, interactive=False)
            mask_select = gr.Dropdown(label="Select mask to edit", choices=[], value=None)
            gr.Markdown("---")
            btn_create_mask = gr.Button("➕ Create new mask from paint", variant="primary", size="lg")
            btn_add    = gr.Button("➕ Add painted region",    variant="primary",   size="lg")
            btn_remove = gr.Button("➖ Remove painted region", variant="stop",      size="lg")
            delete_btn = gr.Button("🗑  Delete Selected Mask",   variant="secondary", size="lg")

    with gr.Tabs():
        with gr.Tab("Single Image"):
            with gr.Row():
                upload_btn = gr.UploadButton("📂 Upload Image", file_types=["image"])
                auto_btn   = gr.Button("🔍 Auto-detect & Segment")
                export_single_btn = gr.Button("💾 Export Single Image")
        with gr.Tab("Batch (ZIP)"):
            with gr.Row():
                zip_upload_btn = gr.UploadButton("📚 Upload ZIP", file_types=[".zip"])
                save_all_btn = gr.Button("💾 Save All (Current Progress)")
                finish_btn = gr.Button("✅ Finish & Export")
            with gr.Row():
                prev_btn = gr.Button("⬅️ Previous")
                skip_btn = gr.Button("⏭️ Skip")
                next_btn = gr.Button("➡️ Next & Save")
            batch_status = gr.Markdown("**Batch Status:** No batch loaded")

    with gr.Accordion("Manual Box → SAM (for missed faces)", open=False):
        gr.Markdown("Enter pixel coordinates of a box around a missed face.")
        with gr.Row():
            bx1 = gr.Number(label="x1", precision=0)
            by1 = gr.Number(label="y1", precision=0)
            bx2 = gr.Number(label="x2", precision=0)
            by2 = gr.Number(label="y2", precision=0)
            box_btn = gr.Button("Segment Box")

    # outputs for image loaders
    batch_outs = [result_img, editor, status, mask_select, batch_status]
    main_outs  = [result_img, editor, status, mask_select]

    upload_btn.upload(load_image,     inputs=upload_btn,           outputs=batch_outs)
    zip_upload_btn.upload(upload_zip, inputs=zip_upload_btn,       outputs=batch_outs)
    
    auto_btn.click(auto_segment,      inputs=result_img,           outputs=main_outs)
    mask_select.change(select_mask,   inputs=mask_select,          outputs=[result_img, editor, status])
    btn_add.click(apply_add,          inputs=editor,               outputs=[result_img, editor, status])
    btn_remove.click(apply_remove,    inputs=editor,               outputs=[result_img, editor, status])
    btn_create_mask.click(create_mask_from_paint, inputs=editor,   outputs=[result_img, editor, status, mask_select])
    delete_btn.click(delete_selected, inputs=result_img,           outputs=main_outs)
    box_btn.click(segment_from_box,   inputs=[bx1,by1,bx2,by2],    outputs=main_outs)
    
    export_single_btn.click(export_coco, inputs=result_img, outputs=status)
    save_all_btn.click(save_all_action, inputs=None, outputs=status)
    finish_btn.click(export_coco, inputs=None, outputs=status)
    
    prev_btn.click(nav_prev, inputs=None, outputs=batch_outs)
    next_btn.click(nav_next, inputs=None, outputs=batch_outs)
    skip_btn.click(nav_skip, inputs=None, outputs=batch_outs)


if __name__ == "__main__":
    demo.launch()