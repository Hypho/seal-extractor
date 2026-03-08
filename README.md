# seal-extractor

**Chinese document seal (stamp) extraction using OpenCV + Vision LLM**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

`seal-extractor` detects red and blue seals in Chinese contract/authorization documents,
crops each seal region, and uses a vision-language model to identify which seal corresponds
to which field — all in a few lines of Python.

---

## How it works

```
Document image
     │
     ▼
① OpenCV HSV segmentation  →  detects red/blue regions
     │
     ▼
② Crop + thumbnail          →  isolates each seal
     │
     ▼
③ Vision LLM (multi-image)  →  reads text & matches fields
     │
     ▼
Structured result dict
```

**No shape heuristics.** The LLM understands the semantic `description` you provide for
each field and decides which detected seal matches — handles circular seals, square seals,
tilted seals, etc.

---

## Installation

```bash
# Clone the repository
git clone https://github.com/Hypho/seal-extractor.git
cd seal-extractor

# Install in editable mode (recommended for development)
pip install -e .

# Or install dependencies directly
pip install opencv-python numpy openai
```

**Requirements:** Python ≥ 3.10

---

## Quick start

```python
from seal_extractor import SealExtractor

extractor = SealExtractor(
    api_key="sk-...",
    base_url="https://api.siliconflow.cn/v1",   # any OpenAI-compatible endpoint
    model="Qwen/Qwen3-VL-72B-Instruct",
)

result = extractor.extract(
    image="contract.jpg",          # file path, Path object, or raw bytes
    fields=[
        {
            "key": "company_seal",
            "label": "Company Seal",
            "description": "Round company seal containing the company name (公章)",
        },
        {
            "key": "legal_seal",
            "label": "Legal Representative Seal",
            "description": "Personal name seal of the legal representative (法人章)",
        },
    ],
)

print(result["company_seal"]["seal_text"])      # "ABC Technology Co., Ltd."
print(result["company_seal"]["bbox"])           # {"x": 312, "y": 890, "width": 95, "height": 96}
# result["company_seal"]["seal_image"] → "data:image/jpeg;base64,..."
```

---

## API reference

### `SealExtractor(api_key, base_url, model, seal_type, temperature)`

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `api_key` | `str` | `OPENAI_API_KEY` env var | LLM provider API key |
| `base_url` | `str` | OpenAI endpoint | Any OpenAI-compatible API base URL |
| `model` | `str` | `"gpt-4o"` | Vision-language model name |
| `seal_type` | `str` | `"red"` | Seal color to detect: `"red"`, `"blue"`, or `"all"` |
| `temperature` | `float` | `0.1` | LLM sampling temperature |

---

### `extractor.extract(image, fields, preprocess=False)`

Full pipeline: detect → crop → LLM match.

**`fields`** — list of dicts, each with:
- `key` *(str)* — identifier used as the result dict key
- `label` *(str)* — human-readable name shown to the LLM
- `description` *(str)* — semantic description used by the LLM to match the correct seal

**Returns** — dict keyed by `key`:

```python
{
    "seal_image":     "data:image/jpeg;base64,...",  # cropped seal (full size)
    "seal_thumbnail": "data:image/jpeg;base64,...",  # ≤ 150 px thumbnail
    "seal_text":      "ABC Technology Co., Ltd.",    # text inside the seal
    "bbox":           {"x": int, "y": int, "width": int, "height": int},
    "reason":         "Matches company seal description",
}
```

Unmatched fields return `None` for all values.

---

### `extractor.detect(image, seal_type=None)`

OpenCV-only detection — **no LLM call**.

```python
seals = extractor.detect("doc.jpg")
# [{"bbox": {...}, "type": "red", "shape": "circular", "area": 7823, ...}, ...]
```

---

### `extractor.preprocess(image, remove_red=True, auto_crop=True)`

Apply image preprocessing and return processed bytes.

- `remove_red=True` — extract red channel to suppress red seal ink, improving OCR
- `auto_crop=True` — detect and crop to the document region

```python
clean_bytes = extractor.preprocess("scan.jpg")
with open("clean.jpg", "wb") as f:
    f.write(clean_bytes)
```

---

### `await extractor.extract_async(image, fields, preprocess=False)`

Async version of `extract()` for use in async frameworks (FastAPI, etc.).

---

## Supported LLM providers

Any provider that exposes an OpenAI-compatible chat completions API with
multi-image support works out of the box:

| Provider | `base_url` | Recommended model |
|----------|-----------|-------------------|
| OpenAI | *(default)* | `gpt-4o` |
| SiliconFlow | `https://api.siliconflow.cn/v1` | `Qwen/Qwen3-VL-72B-Instruct` |
| Ollama (local) | `http://localhost:11434/v1` | `llava` / `qwen2-vl` |

---

## Examples

```bash
# Full extraction
python examples/basic_usage.py path/to/authorization_letter.jpg

# Detection only (no LLM)
python examples/detection_only.py path/to/contract.jpg
```

---

## Development

```bash
git clone https://github.com/Hypho/seal-extractor.git
cd seal-extractor
pip install -e ".[dev]"
pytest tests/
```

---

## License

MIT — see [LICENSE](LICENSE).
