"""
Unit tests for seal_extractor.processor and seal_extractor.detector.
These tests only use OpenCV (no LLM calls).
"""
import os
import pytest
import numpy as np
import cv2

from seal_extractor.processor import remove_red_seal, auto_crop_document, detect_image_quality
from seal_extractor.detector import detect_seals, crop_seal_from_image, create_seal_thumbnail


def _make_white_image(w=400, h=300) -> bytes:
    """Create a plain white JPEG image."""
    img = np.ones((h, w, 3), dtype=np.uint8) * 255
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _make_image_with_red_circle(w=400, h=300) -> bytes:
    """Create a white image with a red circle (simulates a seal)."""
    img = np.ones((h, w, 3), dtype=np.uint8) * 255
    cv2.circle(img, (w // 2, h // 2), min(w, h) // 4, (0, 0, 200), -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


# ---------------------------------------------------------------------------
# processor tests
# ---------------------------------------------------------------------------

class TestRemoveRedSeal:
    def test_returns_bytes_on_valid_input(self):
        img_bytes = _make_white_image()
        result, ok = remove_red_seal(img_bytes)
        assert ok is True
        assert isinstance(result, bytes)
        assert len(result) > 0

    def test_fails_gracefully_on_invalid_input(self):
        result, ok = remove_red_seal(b"not an image")
        assert ok is False
        assert result is None


class TestAutoCropDocument:
    def test_returns_bytes_on_valid_input(self):
        img_bytes = _make_white_image()
        result, ok = auto_crop_document(img_bytes)
        assert ok is True
        assert isinstance(result, bytes)

    def test_fails_gracefully_on_invalid_input(self):
        result, ok = auto_crop_document(b"garbage")
        assert ok is False


class TestDetectImageQuality:
    def test_returns_expected_keys(self):
        img = np.ones((100, 100, 3), dtype=np.uint8) * 128
        quality = detect_image_quality(img)
        assert "sharpness" in quality
        assert "brightness" in quality
        assert "contrast" in quality
        assert isinstance(quality["is_blurry"], bool)


# ---------------------------------------------------------------------------
# detector tests
# ---------------------------------------------------------------------------

class TestDetectSeals:
    def test_no_seals_in_white_image(self):
        img_bytes = _make_white_image()
        seals = detect_seals(img_bytes, seal_type="red")
        assert isinstance(seals, list)

    def test_detects_red_circle(self):
        img_bytes = _make_image_with_red_circle()
        seals = detect_seals(img_bytes, seal_type="red")
        assert len(seals) >= 1
        seal = seals[0]
        assert "bbox" in seal
        assert "type" in seal
        assert seal["type"] == "red"

    def test_seal_type_blue_returns_list(self):
        img_bytes = _make_white_image()
        seals = detect_seals(img_bytes, seal_type="blue")
        assert isinstance(seals, list)


class TestCropSealFromImage:
    def test_crop_valid_bbox(self):
        img_bytes = _make_image_with_red_circle(400, 300)
        bbox = {"x": 50, "y": 50, "width": 100, "height": 100}
        result = crop_seal_from_image(img_bytes, bbox, padding=5)
        assert result is not None
        assert isinstance(result, str)  # base64 string

    def test_crop_invalid_input(self):
        result = crop_seal_from_image(b"bad", {"x": 0, "y": 0, "width": 10, "height": 10})
        assert result is None


class TestCreateSealThumbnail:
    def test_thumbnail_from_bytes(self):
        img_bytes = _make_white_image(300, 300)
        thumb = create_seal_thumbnail(img_bytes, max_size=150)
        assert thumb is not None
        assert isinstance(thumb, bytes)

    def test_thumbnail_from_base64(self):
        import base64
        img_bytes = _make_white_image(300, 300)
        b64 = base64.b64encode(img_bytes).decode()
        thumb = create_seal_thumbnail(b64, max_size=150)
        assert thumb is not None

    def test_thumbnail_respects_max_size(self):
        img_bytes = _make_white_image(600, 600)
        thumb = create_seal_thumbnail(img_bytes, max_size=100)
        assert thumb is not None
        nparr = np.frombuffer(thumb, np.uint8)
        decoded = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        assert max(decoded.shape[:2]) <= 100
