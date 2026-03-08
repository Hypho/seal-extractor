"""
Seal detection utilities.

Provides OpenCV-based detection of red/blue seals in document images,
plus helpers for cropping individual seals and generating thumbnails.
"""
import base64
import logging
from typing import Dict, List, Optional, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Type alias for a bounding-box dict
BBox = Dict[str, int]  # {"x": int, "y": int, "width": int, "height": int}

SealInfo = Dict  # full seal info returned by detect_seals()


def detect_seals(
    image_bytes: bytes,
    seal_type: str = "all",
    min_area: int = 500,
    min_side: int = 30,
    max_results: int = 5,
) -> List[SealInfo]:
    """
    Detect seals (stamps) in a document image using HSV color segmentation.

    Args:
        image_bytes: Raw image bytes (JPEG/PNG/etc.)
        seal_type: Which seal colors to detect — ``"red"``, ``"blue"``, or ``"all"``
        min_area: Minimum contour area in pixels (default 500)
        min_side: Minimum bounding-box side length in pixels (default 30)
        max_results: Maximum number of seals returned, sorted by area descending (default 5)

    Returns:
        List of seal dicts, each containing::

            {
                "bbox":         {"x": int, "y": int, "width": int, "height": int},
                "type":         "red" | "blue",
                "area":         int,
                "circularity":  float,   # 1.0 = perfect circle
                "shape":        "circular" | "square" | "other",
                "aspect_ratio": float,
                "extent":       float,   # area / bbox_area
            }
    """
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return []

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        seals: List[SealInfo] = []
        morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

        def _process_mask(mask: np.ndarray, color_label: str) -> None:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, morph_kernel, iterations=2)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  morph_kernel, iterations=1)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < min_area:
                    continue
                x, y, w, h = cv2.boundingRect(contour)
                if w < min_side or h < min_side:
                    continue
                perimeter = cv2.arcLength(contour, True)
                if perimeter == 0:
                    continue
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                ar = max(w, h) / max(min(w, h), 1)
                extent = area / max(w * h, 1)
                is_circular = circularity > 0.7
                is_square = not is_circular and (0.8 < ar < 1.2) and extent > 0.7
                if circularity > 0.5 or (w > 50 and h > 50):
                    shape = "circular" if is_circular else ("square" if is_square else "other")
                    seals.append({
                        "bbox": {"x": int(x), "y": int(y), "width": int(w), "height": int(h)},
                        "type": color_label,
                        "area": int(area),
                        "circularity": float(circularity),
                        "shape": shape,
                        "aspect_ratio": float(ar),
                        "extent": float(extent),
                    })

        # Red seals — red wraps around both ends of the hue axis
        if seal_type in ("red", "all"):
            m1 = cv2.inRange(hsv, np.array([0,   50, 50]), np.array([10,  255, 255]))
            m2 = cv2.inRange(hsv, np.array([170, 50, 50]), np.array([180, 255, 255]))
            _process_mask(cv2.bitwise_or(m1, m2), "red")

        # Blue seals
        if seal_type in ("blue", "all"):
            mask_blue = cv2.inRange(hsv, np.array([100, 50, 50]), np.array([130, 255, 255]))
            _process_mask(mask_blue, "blue")

        seals.sort(key=lambda s: s["area"], reverse=True)
        return seals[:max_results]

    except Exception as e:
        logger.error(f"detect_seals error: {e}")
        return []


def crop_seal_from_image(
    image_bytes: bytes,
    bbox: BBox,
    padding: int = 20,
) -> Optional[str]:
    """
    Crop a seal region from the source image and return it as a Base64 string.

    Args:
        image_bytes: Original image bytes
        bbox: Bounding box dict with keys ``x``, ``y``, ``width``, ``height``
        padding: Extra pixels to include around the bounding box (default 20)

    Returns:
        Base64-encoded JPEG string, or ``None`` on failure.
    """
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return None

        h_img, w_img = img.shape[:2]
        x = max(0, int(bbox.get("x", 0)) - padding)
        y = max(0, int(bbox.get("y", 0)) - padding)
        w = min(int(bbox.get("width", 0)) + 2 * padding, w_img - x)
        h = min(int(bbox.get("height", 0)) + 2 * padding, h_img - y)

        if w <= 0 or h <= 0:
            return None

        cropped = img[y:y + h, x:x + w]
        ok, buf = cv2.imencode(".jpg", cropped, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return base64.b64encode(buf.tobytes()).decode("utf-8") if ok else None

    except Exception as e:
        logger.error(f"crop_seal_from_image error: {e}")
        return None


def create_seal_thumbnail(
    image_data: Union[bytes, str],
    max_size: int = 150,
) -> Optional[bytes]:
    """
    Generate a thumbnail of a seal image while preserving aspect ratio.

    Args:
        image_data: Seal image as raw bytes **or** a Base64-encoded string
        max_size: Maximum side length in pixels (default 150)

    Returns:
        Thumbnail as raw bytes, or ``None`` on failure.
    """
    try:
        if isinstance(image_data, str):
            image_data = base64.b64decode(image_data)

        nparr = np.frombuffer(image_data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return None

        h, w = img.shape[:2]
        scale = min(max_size / w, max_size / h, 1.0)

        if scale >= 1.0:
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
            return buf.tobytes() if ok else None

        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 90])
        return buf.tobytes() if ok else None

    except Exception as e:
        logger.error(f"create_seal_thumbnail error: {e}")
        return None
