import numpy as np

_detector = None
_backend = None


def _load_retinaface():
    """Try to load RetinaFace (best quality)."""
    from retinaface import RetinaFace
    return RetinaFace


def _load_mediapipe():
    """Try to load MediaPipe face detection (good quality, fast)."""
    from mediapipe.python.solutions import face_detection as mp_face
    detector = mp_face.FaceDetection(model_selection=1, min_detection_confidence=0.3)
    return detector


def _load_opencv_yunet():
    """Try YuNet — OpenCV's newer face detector, much better than SSD."""
    import cv2
    import urllib.request, os
    MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "checkpoints", "face_detection_yunet_2023mar.onnx")
    if not os.path.exists(MODEL_PATH):
        print("Downloading YuNet face detector (~400KB)...")
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        urllib.request.urlretrieve(
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            MODEL_PATH,
        )
    detector = cv2.FaceDetectorYN.create(MODEL_PATH, "", (320, 320), score_threshold=0.6, nms_threshold=0.3)
    return detector


def _init():
    global _detector, _backend
    if _detector is not None:
        return

    # Try backends in order of quality
    for name, loader in [
        ("retinaface", _load_retinaface),
        ("mediapipe",  _load_mediapipe),
        ("yunet",      _load_opencv_yunet),
    ]:
        try:
            _detector = loader()
            _backend = name
            print(f"Face detector: using {name}")
            return
        except Exception as e:
            print(f"Face detector: {name} not available ({e})")

    raise RuntimeError(
        "No face detector available. Install one:\n"
        "  pip install retinaface-pytorch   (best)\n"
        "  pip install mediapipe            (good)\n"
        "  pip install opencv-python>=4.8   (yunet, already included)"
    )


def detect_faces(image_rgb: np.ndarray, conf_threshold: float = 0.3):
    """
    Detect faces in an RGB image using the best available detector.
    Returns list of [x1, y1, x2, y2] boxes in pixel coords.
    """
    _init()
    h, w = image_rgb.shape[:2]

    if _backend == "retinaface":
        return _detect_retinaface(image_rgb, conf_threshold)
    elif _backend == "mediapipe":
        return _detect_mediapipe(image_rgb, w, h)
    elif _backend == "yunet":
        return _detect_yunet(image_rgb, w, h)
    return []


def _detect_retinaface(image_rgb, conf_threshold):
    import cv2
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    faces = _detector.detect_faces(bgr)
    boxes = []
    for key in faces:
        face = faces[key]
        score = face.get("score", 1.0)
        if score < conf_threshold:
            continue
        x1, y1, x2, y2 = face["facial_area"]
        # Add a small padding around the face
        pw = int((x2 - x1) * 0.1)
        ph = int((y2 - y1) * 0.1)
        h, w = image_rgb.shape[:2]
        boxes.append([
            max(0, x1 - pw), max(0, y1 - ph),
            min(w, x2 + pw), min(h, y2 + ph),
        ])
    return boxes


def _detect_mediapipe(image_rgb, w, h):
    results = _detector.process(image_rgb)
    boxes = []
    if not results.detections:
        return boxes
    for det in results.detections:
        bb = det.location_data.relative_bounding_box
        x1 = max(0, int(bb.xmin * w))
        y1 = max(0, int(bb.ymin * h))
        x2 = min(w, int((bb.xmin + bb.width) * w))
        y2 = min(h, int((bb.ymin + bb.height) * h))
        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2, y2])
    return boxes


def _detect_yunet(image_rgb, w, h):
    import cv2
    bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    _detector.setInputSize((w, h))
    _, faces = _detector.detect(bgr)
    boxes = []
    if faces is None:
        return boxes
    for face in faces:
        x, y, fw, fh = face[:4].astype(int)
        boxes.append([
            max(0, x), max(0, y),
            min(w, x + fw), min(h, y + fh),
        ])
    return boxes