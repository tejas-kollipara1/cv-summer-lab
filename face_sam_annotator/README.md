# Face SAM Annotator

Auto-detect faces → SAM segmentation → manual correction → export COCO JSON.

---

## Folder structure

```
face_sam_annotator/
├── app.py                  # Gradio UI (interactive annotation)
├── batch_annotate.py       # Headless batch processing (no UI)
├── requirements.txt
├── checkpoints/            # Put SAM weights here
├── output/                 # annotations.json saved here
└── utils/
    ├── face_detector.py    # OpenCV DNN face detector
    ├── mask_utils.py       # Mask → RLE / polygon / bbox helpers
    └── coco_exporter.py    # COCO JSON builder
```

---

## Setup (run once)

### 1. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

> If you have a GPU (NVIDIA), install the matching CUDA version of PyTorch from https://pytorch.org/get-started/locally/ **before** running the above.

### 3. Download the SAM checkpoint

```bash
# Make the checkpoints folder
mkdir -p checkpoints

# Download SAM ViT-B (~375 MB) — fastest, good quality
curl -L https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth -o checkpoints/sam_vit_b_01ec64.pth
```

> Want higher quality? Use ViT-H (~2.5 GB):
> ```bash
> curl -L https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth -o checkpoints/sam_vit_h_4b8939.pth
> ```
> Then change `SAM_CHECKPOINT` and `SAM_MODEL_TYPE` at the top of `app.py` / `batch_annotate.py`.

---

## Run the interactive Gradio app

```bash
python app.py
```

Open your browser at **http://localhost:7860**

### Workflow in the UI

#### Single Image Mode
1. Go to the **Single Image** tab, click **Upload Image**, and pick an image.
2. Click **Auto-detect & Segment Faces** — colored masks appear.
3. **Select a mask** from the "Select mask to edit" dropdown.
4. **Refine with paint:** Brush over the area you want to modify on the "Paint here" canvas, then click **Add painted region** or **Remove painted region**.
5. To create a completely new mask manually, brush over a face and click **Create new mask from paint**.
6. Use **Delete Selected Mask** to remove bad masks.
7. To segment a missed face with bounding boxes: open **Manual Box → SAM**, enter pixel coordinates, and click **Segment Box**.
8. Click **Export Single Image** → saved to `output/annotations.json` in COCO format.

#### Batch (ZIP) Mode
1. Go to the **Batch (ZIP)** tab and click **Upload ZIP** to upload a folder of images. 
2. The app will auto-segment the first image.
3. Edit the masks as necessary using the paint tools.
4. Use **Skip**, **Previous**, and **Next & Save** buttons to navigate through the images. Your progress is cached automatically as you navigate.
5. You can click **Save All (Current Progress)** at any time to checkpoint your annotations.
6. Once finished, click **Finish & Export** to generate a single COCO JSON file aggregating all annotated images.

---

## Run batch processing (no UI)

Process a whole folder of images headlessly:

```bash
python batch_annotate.py --input_dir path/to/your/images --output_dir output
```

Optional flags:
```
--checkpoint   path to SAM .pth file   (default: checkpoints/sam_vit_b_01ec64.pth)
--model_type   vit_b | vit_l | vit_h   (default: vit_b)
--conf         face detector threshold  (default: 0.5)
```

Example:
```bash
python batch_annotate.py --input_dir ./dataset/images --output_dir ./dataset/annotations --conf 0.4
```

---

## Output format

`output/annotations.json` is a valid COCO-format file:

```json
{
  "images": [
    { "id": 1, "file_name": "photo.jpg", "width": 1280, "height": 720 }
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 1,
      "segmentation": [[x1, y1, x2, y2, ...]],
      "area": 14823,
      "bbox": [120, 80, 180, 210],
      "iscrowd": 0
    }
  ],
  "categories": [
    { "id": 1, "name": "face", "supercategory": "person" }
  ]
}
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `No module named 'segment_anything'` | Run `pip install git+https://github.com/facebookresearch/segment-anything.git` |
| `FileNotFoundError: checkpoints/sam_vit_b...` | Download the checkpoint (step 3 above) |
| Face detector downloads models slowly | They download once into `checkpoints/` automatically |
| CUDA out of memory | Switch to `vit_b` or add `--model_type vit_b` |
| Gradio port already in use | Change `demo.launch(server_port=7861)` in `app.py` |
