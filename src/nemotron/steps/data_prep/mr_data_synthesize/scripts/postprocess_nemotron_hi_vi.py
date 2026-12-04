#!/usr/bin/env python3
"""Filter translated rows that are not in the target language.

Drops a row when the question, thinking, or output uses a script that is not
the target language, or when the question still contains a passage in the
source language. Defaults are Vietnamese as the target and English as the
source. Rejected rows are appended to the rejected file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from native_reasoning.data.hi_vi_filter import filter_translations  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--rejected", type=Path, required=True)
    parser.add_argument("--target", default="vi", help="ISO code of the translated language")
    parser.add_argument("--source", default="en", help="ISO code of the language that was translated")
    args = parser.parse_args()
    counts = filter_translations(args.input, args.rejected, target=args.target, source_lang=args.source)
    print("FILTER " + json.dumps(counts), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
