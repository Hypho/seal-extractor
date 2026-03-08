"""
Image preprocessing utilities.

Provides red-seal removal, automatic document cropping,
image quality detection, and skew correction.
"""
import cv2
import numpy as np
import logging
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


def detect_image_quality(img: np.ndarray) -> dict:
    """
    Assess image quality (sharpness, brightness, contrast).

    Args:
        img: OpenCV image array (BGR or grayscale)

    Returns:
        dict with keys: sharpness, brightness, contrast,
                        is_blurry, is_dark, is_low_contrast
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    mean_brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    return {
        "sharpness": laplacian_var,
        "brightness": mean_brightness,
        "contrast": contrast,
        "is_blurry": bool(laplacian_var < 100),
        "is_dark": bool(mean_brightness < 80),
        "is_low_contrast": bool(contrast < 30),
    }


def detect_and_correct_skew(img: np.ndarray, max_angle: float = 15.0) -> Tuple[np.ndarray, float]:
    """
    Detect and correct image skew using Hough line transform.

    Args:
        img: Input image (BGR or grayscale)
        max_angle: Maximum correction angle in degrees (default 15)

    Returns:
        (corrected_img, angle_degrees)  — returns original if correction not needed
    """
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLines(edges, 1, np.pi / 180, 200)

        if lines is None or len(lines) < 5:
            return img, 0.0

        angles = []
        for line in lines[:20]:
            rho, theta = line[0]
            angle = (theta * 180 / np.pi) - 90
            if abs(angle) < max_angle:
                angles.append(angle)

        if not angles:
            return img, 0.0

        median_angle = float(np.median(angles))
        if abs(median_angle) < 0.5:
            return img, 0.0

        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
        corrected = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE)
        return corrected, median_angle

    except Exception as e:
        logger.error(f"Skew correction failed: {e}")
        return img, 0.0


def remove_red_seal(
    image_bytes: bytes,
    clahe_clip_limit: float = 2.0,
    denoise: bool = True,
) -> Tuple[Optional[bytes], bool]:
    """
    Remove red seal interference by extracting the red channel.

    The red channel naturally separates red ink (high R value ≈ white)
    from black text (low R value ≈ black), producing a clean grayscale
    image suitable for OCR or further processing.

    Args:
        image_bytes: Raw image bytes (JPEG/PNG/etc.)
        clahe_clip_limit: CLAHE contrast limit — higher = stronger enhancement (default 2.0)
        denoise: Whether to apply fast non-local means denoising (default True)

    Returns:
        (processed_bytes, success) tuple.
        processed_bytes is None when success is False.
    """
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return None, False

        # BGR → extract R channel (index 2)
        red_channel = img[:, :, 2]

        # Adaptive CLAHE enhancement
        h, w = red_channel.shape
        tile_size = max(8, min(h, w) // 32)
        clahe = cv2.createCLAHE(clipLimit=clahe_clip_limit,
                                 tileGridSize=(tile_size, tile_size))
        enhanced = clahe.apply(red_channel)

        if denoise:
            enhanced = cv2.fastNlMeansDenoising(
                enhanced, None, h=10, templateWindowSize=7, searchWindowSize=21
            )

        ok, buf = cv2.imencode(".jpg", enhanced, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return (buf.tobytes(), True) if ok else (None, False)

    except Exception as e:
        logger.error(f"remove_red_seal error: {e}")
        return None, False


# ---------------------------------------------------------------------------
# Internal cropping helpers (not part of the public API)
# ---------------------------------------------------------------------------

def _crop_by_largest_component(img: np.ndarray, min_area_ratio: float = 0.1):
    h_img, w_img = img.shape[:2]
    img_area = h_img * w_img
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    _, b1 = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    b2 = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY, 11, 2)
    c1 = b1[h_img // 4:3 * h_img // 4, w_img // 4:3 * w_img // 4]
    c2 = b2[h_img // 4:3 * h_img // 4, w_img // 4:3 * w_img // 4]
    binary = b1 if np.std(c1) < np.std(c2) else b2

    center = binary[h_img // 4:3 * h_img // 4, w_img // 4:3 * w_img // 4]
    if np.mean(center) < 127:
        binary = cv2.bitwise_not(binary)

    ks = max(30, min(h_img, w_img) // 20)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ks, ks))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=5)

    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n < 2:
        return None

    best_label = max(range(1, n), key=lambda i: stats[i, cv2.CC_STAT_AREA])
    if stats[best_label, cv2.CC_STAT_AREA] < min_area_ratio * img_area:
        return None

    return (stats[best_label, cv2.CC_STAT_LEFT],
            stats[best_label, cv2.CC_STAT_TOP],
            stats[best_label, cv2.CC_STAT_WIDTH],
            stats[best_label, cv2.CC_STAT_HEIGHT])


def _crop_by_edges(img: np.ndarray, min_area_ratio: float = 0.15):
    h_img, w_img = img.shape[:2]
    img_area = h_img * w_img
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blurred = cv2.bilateralFilter(gray, 9, 75, 75)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    center = binary[h_img // 4:3 * h_img // 4, w_img // 4:3 * w_img // 4]
    if np.mean(center) < 127:
        binary = cv2.bitwise_not(binary)
    ks = max(15, min(h_img, w_img) // 40)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ks, ks))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    valid = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area_ratio * img_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if w * h == 0:
            continue
        extent = area / (w * h)
        ar = max(w, h) / max(min(w, h), 1)
        if extent > 0.25 and 1.1 < ar < 15:
            cx, cy = x + w / 2, y + h / 2
            cs = 1.0 - (abs(cx - w_img / 2) / (w_img / 2) + abs(cy - h_img / 2) / (h_img / 2)) / 2
            valid.append((c, area, extent, cs))
    if not valid:
        return None
    best = max(valid, key=lambda v: v[1] * v[2] * (1 + v[3] * 0.3))[0]
    return cv2.boundingRect(best)


def _crop_by_hsv(img: np.ndarray, min_area_ratio: float = 0.15):
    h_img, w_img = img.shape[:2]
    img_area = h_img * w_img
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mb = np.mean(gray)
    v_min = 80 if mb < 80 else (100 if mb < 120 else (120 if mb < 150 else 130))
    mask = cv2.inRange(hsv, np.array([0, 0, v_min]), np.array([180, 100, 255]))
    ks = max(15, min(h_img, w_img) // 40)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ks, ks))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    it = max(2, min(h_img, w_img) // 150)
    mask = cv2.erode(mask, None, iterations=it)
    mask = cv2.dilate(mask, None, iterations=it)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    valid = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area_ratio * img_area:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if w * h == 0:
            continue
        extent = area / (w * h)
        ar = max(w, h) / max(min(w, h), 1)
        if extent > 0.3 and 1.1 < ar < 12:
            cx, cy = x + w / 2, y + h / 2
            cs = 1.0 - (abs(cx - w_img / 2) / (w_img / 2) + abs(cy - h_img / 2) / (h_img / 2)) / 2
            valid.append((c, area, extent, cs))
    if not valid:
        return None
    best = max(valid, key=lambda v: v[1] * v[2] * (1 + v[3] * 0.3))[0]
    return cv2.boundingRect(best)


def _crop_by_hough_lines(img: np.ndarray, min_area_ratio: float = 0.15):
    h_img, w_img = img.shape[:2]
    img_area = h_img * w_img
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges = cv2.dilate(edges, kernel, iterations=2)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100,
                             minLineLength=min(h_img, w_img) // 4,
                             maxLineGap=50)
    if lines is None or len(lines) < 4:
        return None
    top_y, bottom_y, left_x, right_x = h_img, 0, w_img, 0
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if abs(y2 - y1) < abs(x2 - x1):
            avg_y = (y1 + y2) // 2
            top_y = min(top_y, avg_y)
            bottom_y = max(bottom_y, avg_y)
        else:
            avg_x = (x1 + x2) // 2
            left_x = min(left_x, avg_x)
            right_x = max(right_x, avg_x)
    w, h = right_x - left_x, bottom_y - top_y
    if w <= 0 or h <= 0 or w * h < min_area_ratio * img_area:
        return None
    return (left_x, top_y, w, h)


def _crop_by_center_region(img: np.ndarray, min_area_ratio: float = 0.1):
    h_img, w_img = img.shape[:2]
    img_area = h_img * w_img
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ch, cw = h_img // 2, w_img // 2
    cr = gray[ch - h_img // 4:ch + h_img // 4, cw - w_img // 4:cw + w_img // 4]
    if cr.size == 0:
        return None
    threshold = float(np.median(cr))
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    if np.mean(cr) <= 127:
        binary = cv2.bitwise_not(binary)
    ks = max(30, min(h_img, w_img) // 20)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (ks, ks))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=5)
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n < 2:
        return None
    best = max(range(1, n), key=lambda i: stats[i, cv2.CC_STAT_AREA])
    if stats[best, cv2.CC_STAT_AREA] < min_area_ratio * img_area:
        return None
    return (stats[best, cv2.CC_STAT_LEFT], stats[best, cv2.CC_STAT_TOP],
            stats[best, cv2.CC_STAT_WIDTH], stats[best, cv2.CC_STAT_HEIGHT])


def auto_crop_document(
    image_bytes: bytes,
    padding_ratio: float = 0.02,
    min_area_ratio: float = 0.1,
) -> Tuple[Optional[bytes], bool]:
    """
    Multi-strategy document auto-crop.

    Tries five strategies in order and picks the highest-quality result:
      1. Largest connected component (most reliable)
      2. Edge detection (dark/complex backgrounds)
      3. HSV color segmentation (light/white backgrounds)
      4. Hough line detection (sharp document edges)
      5. Center-region analysis (fallback)

    Args:
        image_bytes: Raw image bytes
        padding_ratio: Extra padding around the detected region (default 2%)
        min_area_ratio: Minimum valid region as fraction of total image (default 10%)

    Returns:
        (cropped_bytes, success) tuple.
    """
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return None, False

        h_img, w_img = img.shape[:2]
        img_area = h_img * w_img

        results = []
        for fn in [_crop_by_largest_component, _crop_by_edges,
                   _crop_by_hsv, _crop_by_hough_lines, _crop_by_center_region]:
            bbox = fn(img, min_area_ratio)
            if bbox:
                x, y, w, h = bbox
                edge_margin = min(x, y, w_img - x - w, h_img - y - h) / max(h_img, w_img)
                quality = (w * h / img_area) * (1 + edge_margin * 0.5)
                results.append((bbox, quality))

        if not results:
            logger.warning("All crop strategies failed — using conservative center crop")
            m = 0.1
            x, y = int(w_img * m), int(h_img * m)
            w, h = int(w_img * (1 - 2 * m)), int(h_img * (1 - 2 * m))
            cropped = img[y:y + h, x:x + w]
        else:
            (x, y, w, h), _ = max(results, key=lambda r: r[1])
            pad = int(max(h_img, w_img) * padding_ratio)
            nx, ny = max(0, x - pad), max(0, y - pad)
            nw = min(w_img - nx, w + 2 * pad)
            nh = min(h_img - ny, h + 2 * pad)
            cropped = img[ny:ny + nh, nx:nx + nw]

        ok, buf = cv2.imencode(".jpg", cropped, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return (buf.tobytes(), True) if ok else (None, False)

    except Exception as e:
        logger.error(f"auto_crop_document error: {e}")
        return None, False
