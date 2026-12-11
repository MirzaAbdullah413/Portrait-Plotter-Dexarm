from pathlib import Path
import threading
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from app_paths import get_default_dataset_dir, resolve_model_path

SIZE = 512               # size of the aligned output image
EYE_DIST_FRAC = 0.20     # distance between the eyes will be 0.20 * 512
EYE_Y_FRAC = 0.42        # position of eyes from the top of the image
MIN_SCORE = 0.7          # confidence threshold for detecting the face
MIN_FACE_PX = 80         # minimum width of the detected face box
MIN_IMAGE_DIM_PX = 128   # image width and height must both be strictly > 128 px

_REMBG_SESSION = None
_REMBG_LOCK = threading.Lock()


def get_rembg_session():
    """Return a cached rembg session so repeated runs do not reload ONNX weights."""
    global _REMBG_SESSION
    with _REMBG_LOCK:
        if _REMBG_SESSION is None:
            from rembg import new_session
            _REMBG_SESSION = new_session()
        return _REMBG_SESSION


def load_image(image_path: Path) -> np.ndarray:
    """Load a BGR image from disk, supporting spaces and Unicode paths on Windows."""
    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError(f"Input image not found: {p}")
    data = np.fromfile(str(p), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image file: {p}")
    return img


def validate_image_size(img: np.ndarray) -> tuple[int, int]:
    """Ensure image dimensions are strictly larger than 128px on both sides."""
    h, w = img.shape[:2]
    if w <= MIN_IMAGE_DIM_PX or h <= MIN_IMAGE_DIM_PX:
        raise ValueError(
            f"Image resolution is {w}x{h}px. Both width and height must be larger than {MIN_IMAGE_DIM_PX}px."
        )
    return w, h


def run_preprocessing(
    input_image_path,
    output_dir=None,
    session=None,
    model_path=None,
    log_cb=None,
):
    """Validate image size & human face, align face, and remove background."""
    def log(msg: str):
        if log_cb:
            log_cb(msg)
        else:
            print(msg)

    out_dir = Path(output_dir) if output_dir is not None else get_default_dataset_dir()
    out_dir.mkdir(parents=True, exist_ok=True)

    tflite_path = Path(model_path) if model_path is not None else resolve_model_path("blaze_face_short_range.tflite")
    if not tflite_path.exists():
        raise FileNotFoundError(f"Face detector model not found: {tflite_path}")

    img = load_image(Path(input_image_path))
    w, h = validate_image_size(img)
    log(f"Input image loaded: {w}x{h}px (passes > {MIN_IMAGE_DIM_PX}px check)")

    # Use model_asset_buffer so MediaPipe C++ does not fail on special Windows paths.
    model_bytes = tflite_path.read_bytes()
    options = vision.FaceDetectorOptions(
        base_options=python.BaseOptions(model_asset_buffer=model_bytes),
        running_mode=vision.RunningMode.IMAGE,
        min_detection_confidence=0.5,
    )

    rgb_full = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_full)

    with vision.FaceDetector.create_from_options(options) as detector:
        result = detector.detect(mp_image)

    if not result.detections:
        raise ValueError("No human face detected in the image. Please select a photo with a clear human face.")

    det = max(result.detections, key=lambda d: d.bounding_box.width)
    bb = det.bounding_box
    x, y, bw, bh = int(bb.origin_x), int(bb.origin_y), int(bb.width), int(bb.height)
    score = float(det.categories[0].score)
    if score < MIN_SCORE or bw < MIN_FACE_PX:
        raise ValueError(
            f"Human face too weak or too small (score={score:.2f}, min={MIN_SCORE}; "
            f"face width={bw}px, min={MIN_FACE_PX}px)."
        )
    log(f"Human face detected: score={score:.2f}, box={bw}x{bh}px at ({x}, {y})")

    kp = det.keypoints
    p0 = np.array([kp[0].x * w, kp[0].y * h])
    p1 = np.array([kp[1].x * w, kp[1].y * h])
    left, right = (p0, p1) if p0[0] < p1[0] else (p1, p0)

    d = right - left
    angle = np.degrees(np.arctan2(d[1], d[0]))
    mid = (left + right) / 2
    eye_dist = np.hypot(*d)
    if eye_dist < 1e-6:
        raise ValueError("Detected eye landmarks are invalid; cannot align face.")
    scale = SIZE * EYE_DIST_FRAC / eye_dist

    M = cv2.getRotationMatrix2D((float(mid[0]), float(mid[1])), angle, scale)
    M[0, 2] += SIZE / 2 - mid[0]
    M[1, 2] += SIZE * EYE_Y_FRAC - mid[1]

    crop = cv2.warpAffine(
        img, M, (SIZE, SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )
    aligned_path = out_dir / "face_aligned.png"
    cv2.imwrite(str(aligned_path), crop)

    from rembg import remove
    active_session = session if session is not None else get_rembg_session()
    rgb_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    rgba = remove(rgb_crop, session=active_session)
    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    white = np.full_like(rgba[:, :, :3], 255)
    nobg_rgb = (rgba[:, :, :3] * alpha + white * (1 - alpha)).astype(np.uint8)
    nobg_bgr = cv2.cvtColor(nobg_rgb, cv2.COLOR_RGB2BGR)

    nobg_path = out_dir / "face_nobg.png"
    mask_path = out_dir / "face_mask.png"
    cv2.imwrite(str(nobg_path), nobg_bgr)
    cv2.imwrite(str(mask_path), (alpha[:, :, 0] * 255).astype(np.uint8))

    log(f"Saved aligned face, background-removed image, and mask to {out_dir}")
    return {
        "aligned_path": aligned_path,
        "nobg_path": nobg_path,
        "mask_path": mask_path,
        "width": w,
        "height": h,
        "face_score": score,
        "face_bbox": (x, y, bw, bh),
        "session": active_session,
    }


def main():
    default_img = get_default_dataset_dir() / "photo10.jpg"
    run_preprocessing(default_img)


if __name__ == "__main__":
    main()
