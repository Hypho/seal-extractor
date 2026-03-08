"""
Basic usage example — extract company seal and legal representative seal
from a contract or authorization letter.

Run:
    pip install seal-extractor
    export OPENAI_API_KEY=sk-...
    python examples/basic_usage.py path/to/document.jpg
"""

import sys
import json
from seal_extractor import SealExtractor


def main(image_path: str) -> None:
    # ------------------------------------------------------------------ #
    # 1. Create the extractor
    #    Point base_url at any OpenAI-compatible endpoint.
    #    Here we use SiliconFlow (hosts Qwen VL models).
    # ------------------------------------------------------------------ #
    extractor = SealExtractor(
        api_key="YOUR_API_KEY",                         # or set OPENAI_API_KEY env var
        base_url="https://api.siliconflow.cn/v1",       # remove for official OpenAI
        model="Qwen/Qwen3-VL-72B-Instruct",
    )

    # ------------------------------------------------------------------ #
    # 2. Define the fields you want to extract
    #    The 'description' is the key: the LLM uses it to decide which
    #    detected seal matches which field.
    # ------------------------------------------------------------------ #
    fields = [
        {
            "key": "company_seal",
            "label": "Company Seal",
            "description": (
                "Round company seal (公章) containing the company name, "
                "usually with '公司', '有限', or '股份' in the text"
            ),
        },
        {
            "key": "legal_seal",
            "label": "Legal Representative Seal",
            "description": (
                "Personal name seal (法人章) of the legal representative, "
                "typically 2-4 Chinese characters forming a person's name"
            ),
        },
    ]

    # ------------------------------------------------------------------ #
    # 3. Extract!
    # ------------------------------------------------------------------ #
    print(f"Processing: {image_path}")
    result = extractor.extract(image=image_path, fields=fields)

    # ------------------------------------------------------------------ #
    # 4. Display results
    # ------------------------------------------------------------------ #
    for key, info in result.items():
        print(f"\n=== {key} ===")
        if info["seal_text"]:
            print(f"  Text   : {info['seal_text']}")
            print(f"  Bbox   : {info['bbox']}")
            print(f"  Reason : {info['reason']}")
            # info["seal_image"] contains a data-URI you can save or display
            has_image = info["seal_image"] is not None
            print(f"  Image  : {'✓ available' if has_image else '✗ not available'}")
        else:
            print(f"  Not found — {info['reason']}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python basic_usage.py <image_path>")
        sys.exit(1)
    main(sys.argv[1])
