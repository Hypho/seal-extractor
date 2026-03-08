"""
SealExtractor — the main public API.

Combines OpenCV-based seal detection with a vision-language model
to locate, crop, and semantically identify seals in document images.
"""
import asyncio
import base64
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from openai import AsyncOpenAI, OpenAI

from .detector import crop_seal_from_image, create_seal_thumbnail, detect_seals
from .processor import auto_crop_document, remove_red_seal

logger = logging.getLogger(__name__)

# Supported image input types
ImageInput = Union[str, Path, bytes]

# Default OpenAI-compatible base URL
_OPENAI_BASE_URL = "https://api.openai.com/v1"


def _load_image_bytes(image: ImageInput) -> bytes:
    """Resolve ImageInput to raw bytes."""
    if isinstance(image, (str, Path)):
        with open(image, "rb") as f:
            return f.read()
    if isinstance(image, bytes):
        return image
    raise TypeError(f"Unsupported image type: {type(image)}")


def _b64(data: Union[bytes, str]) -> str:
    if isinstance(data, str):
        return data
    return base64.b64encode(data).decode("utf-8")


class SealExtractor:
    """
    Extract and identify seals (stamps) from document images.

    The extraction pipeline:
      1. **Detect** — OpenCV HSV segmentation finds red/blue seal regions
      2. **Crop**   — each region is cropped with padding and encoded as JPEG
      3. **Match**  — a vision-language model maps each cropped seal to the
                      user-defined fields based on their ``description``

    Quick start::

        from seal_extractor import SealExtractor

        extractor = SealExtractor(
            api_key="sk-...",
            base_url="https://api.siliconflow.cn/v1",   # any OpenAI-compatible endpoint
            model="Qwen/Qwen3-VL-72B-Instruct",
        )

        result = extractor.extract(
            image="contract.jpg",
            fields=[
                {
                    "key": "company_seal",
                    "label": "Company Seal",
                    "description": "Round company seal containing the company name",
                },
                {
                    "key": "legal_seal",
                    "label": "Legal Representative Seal",
                    "description": "Personal name seal of the legal representative (2-4 Chinese characters)",
                },
            ],
        )
        # result["company_seal"]["seal_text"]  → "ABC Technology Co., Ltd."
        # result["company_seal"]["seal_image"] → "data:image/jpeg;base64,..."

    Args:
        api_key: API key for the LLM provider.  Falls back to the
            ``OPENAI_API_KEY`` environment variable when omitted.
        base_url: Base URL of an OpenAI-compatible API endpoint.
            Defaults to the official OpenAI endpoint.
        model: Vision-language model name (must support multi-image input).
        seal_type: Which seal colors to detect — ``"red"`` (default),
            ``"blue"``, or ``"all"``.
        temperature: Sampling temperature for the LLM (default 0.1).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = "gpt-4o",
        seal_type: str = "red",
        temperature: float = 0.1,
    ) -> None:
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        resolved_url = base_url or _OPENAI_BASE_URL

        self._sync_client = OpenAI(api_key=resolved_key, base_url=resolved_url)
        self._async_client = AsyncOpenAI(api_key=resolved_key, base_url=resolved_url)
        self.model = model
        self.seal_type = seal_type
        self.temperature = temperature

    # ------------------------------------------------------------------
    # Public synchronous API
    # ------------------------------------------------------------------

    def detect(
        self,
        image: ImageInput,
        seal_type: Optional[str] = None,
    ) -> List[Dict]:
        """
        Detect seal regions in an image (no LLM required).

        Args:
            image: File path, ``Path`` object, or raw ``bytes``
            seal_type: Override the instance-level ``seal_type`` for this call

        Returns:
            List of seal dicts — see :func:`~seal_extractor.detector.detect_seals`
            for the full structure.
        """
        img_bytes = _load_image_bytes(image)
        return detect_seals(img_bytes, seal_type=seal_type or self.seal_type)

    def preprocess(
        self,
        image: ImageInput,
        remove_red: bool = True,
        auto_crop: bool = True,
    ) -> bytes:
        """
        Apply image preprocessing (red-seal removal and/or auto-crop).

        Args:
            image: File path, ``Path`` object, or raw ``bytes``
            remove_red: Extract red channel to suppress red seal ink (default True)
            auto_crop: Crop to the document region (default True)

        Returns:
            Processed image as JPEG bytes.  Returns the original bytes if all
            processing steps fail.
        """
        img_bytes = _load_image_bytes(image)
        if remove_red:
            result, ok = remove_red_seal(img_bytes)
            if ok:
                img_bytes = result
        if auto_crop:
            result, ok = auto_crop_document(img_bytes)
            if ok:
                img_bytes = result
        return img_bytes

    def extract(
        self,
        image: ImageInput,
        fields: List[Dict[str, str]],
        preprocess: bool = False,
    ) -> Dict[str, Any]:
        """
        Extract and identify seals according to user-defined fields.

        Args:
            image: File path, ``Path`` object, or raw ``bytes``
            fields: List of field definitions.  Each entry must have:

                - ``key`` *(str)* — unique field identifier in the result dict
                - ``label`` *(str)* — human-readable name shown to the LLM
                - ``description`` *(str)* — semantic description used by the LLM
                  to match the correct seal

            preprocess: Apply red-seal removal + auto-crop before detection
                (default False — usually not needed for seal extraction)

        Returns:
            Dict keyed by field ``key``.  Each value is::

                {
                    "seal_image":     "data:image/jpeg;base64,...",  # cropped seal
                    "seal_thumbnail": "data:image/jpeg;base64,...",  # 150 px thumbnail
                    "seal_text":      str,        # text recognized inside the seal
                    "bbox":           {x, y, width, height},
                    "reason":         str,        # LLM explanation for the match
                }

            Fields that could not be matched have ``None`` values.
        """
        return asyncio.run(self.extract_async(image, fields, preprocess=preprocess))

    # ------------------------------------------------------------------
    # Public async API
    # ------------------------------------------------------------------

    async def extract_async(
        self,
        image: ImageInput,
        fields: List[Dict[str, str]],
        preprocess: bool = False,
    ) -> Dict[str, Any]:
        """Async version of :meth:`extract`."""
        img_bytes = _load_image_bytes(image)

        if preprocess:
            result, ok = remove_red_seal(img_bytes)
            if ok:
                img_bytes = result

        return await self._extract_seal_fields(img_bytes, fields)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _extract_seal_fields(
        self,
        document_image: bytes,
        seal_fields: List[Dict],
    ) -> Dict[str, Any]:
        """Core extraction pipeline."""
        if not seal_fields:
            return {}

        # 1. Detect seal regions
        all_seals = detect_seals(document_image, seal_type=self.seal_type)

        if not all_seals:
            logger.warning("No seal regions detected")
            return {f["key"]: self._empty_result("No seal detected") for f in seal_fields}

        logger.info(f"Detected {len(all_seals)} seal region(s)")

        # 2. Crop each detected seal
        seal_images = []
        for seal in all_seals:
            b64_crop = crop_seal_from_image(document_image, seal["bbox"])
            if b64_crop is None:
                continue
            thumb_bytes = create_seal_thumbnail(b64_crop)
            seal_images.append({
                "index": len(seal_images),
                "seal_image": b64_crop,
                "seal_thumbnail": _b64(thumb_bytes) if thumb_bytes else None,
                "bbox": seal["bbox"],
                "shape": seal.get("shape", "unknown"),
            })

        if not seal_images:
            logger.warning("All seal crops failed")
            return {f["key"]: self._empty_result("Crop failed") for f in seal_fields}

        # 3. Build prompt
        field_lines = "\n".join(
            f"- **{f.get('label', f['key'])}** ({f['key']}): {f.get('description', '')}"
            for f in seal_fields
        )
        seal_lines = "\n".join(
            f"Seal {i + 1}: shape={s['shape']}, "
            f"position=({s['bbox']['x']}, {s['bbox']['y']}), "
            f"size=({s['bbox']['width']}x{s['bbox']['height']})"
            for i, s in enumerate(seal_images)
        )

        keys_example = json.dumps(
            [{"field_key": f["key"], "seal_index": 0,
              "seal_text": "...", "reason": "..."} for f in seal_fields],
            ensure_ascii=False, indent=2
        )

        prompt = f"""There are {len(seal_images)} seal region(s) detected in the document.

[Fields to extract]
{field_lines}

[Detected seals]
{seal_lines}

[Instructions]
1. Read the text inside each cropped seal image.
2. Match each field to the most suitable seal using the field's label and description.
3. If a field cannot be matched, set seal_index and seal_text to null.

[Image order]
- Image 1: full document (for position reference)
- Images 2+: cropped seal regions in the order listed above

[Output] Return ONLY valid JSON — no markdown fences.
{{
  "matches": {keys_example},
  "unmatched_seals": [],
  "warnings": []
}}

IMPORTANT: seal_index is 0-based (first seal = 0).
"""

        # 4. Call vision LLM with multi-image input
        content: List[Dict] = [{"type": "text", "text": prompt}]
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{_b64(document_image)}"},
        })
        for s in seal_images:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{s['seal_image']}"},
            })

        logger.info(f"Calling LLM: model={self.model}, images={1 + len(seal_images)}")
        response = await self._async_client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": content}],
            temperature=self.temperature,
        )
        raw = response.choices[0].message.content
        logger.info("LLM response received")

        # 5. Parse and map results
        result_json = self._parse_json(raw)
        matches = {m.get("field_key"): m for m in result_json.get("matches", [])}

        output: Dict[str, Any] = {}
        for field in seal_fields:
            key = field["key"]
            match = matches.get(key)
            if match and match.get("seal_index") is not None:
                idx = int(match["seal_index"])
                if 0 <= idx < len(seal_images):
                    si = seal_images[idx]
                    output[key] = {
                        "seal_image": f"data:image/jpeg;base64,{si['seal_image']}",
                        "seal_thumbnail": (
                            f"data:image/jpeg;base64,{si['seal_thumbnail']}"
                            if si.get("seal_thumbnail") else None
                        ),
                        "seal_text": match.get("seal_text"),
                        "bbox": si["bbox"],
                        "reason": match.get("reason", ""),
                    }
                    continue
            output[key] = self._empty_result("Not matched")

        return output

    @staticmethod
    def _parse_json(content: str) -> Dict:
        content = content.replace("```json", "").replace("```", "").strip()
        if content.startswith("\ufeff"):
            content = content[1:]
        try:
            return json.loads(content)
        except json.JSONDecodeError as e:
            logger.error(f"JSON parse error: {e} — raw: {content[:200]}")
            return {}

    @staticmethod
    def _empty_result(reason: str) -> Dict:
        return {
            "seal_image": None,
            "seal_thumbnail": None,
            "seal_text": None,
            "bbox": None,
            "reason": reason,
        }
