#!/usr/bin/env python3
"""Stream the Hindi Multilingual-v2 files into one local JSONL file.

STEM rows whose English reasoning matches Nemotron-Science-v1 also receive
the original English prompt and answer. Math and code rows keep the English
reasoning that is already in the Hindi file. A 30-row STEM pilot is written
as soon as the STEM file has been scanned.
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from native_reasoning.data.hi_vi import (  # noqa: E402
    HI_FILES,
    HI_REPO,
    PilotPicker,
    attach_english_seed,
    index_science_reasoning,
    iter_hi_lines,
    pack_hi_row,
)

OUT = ROOT / "artifacts" / "l2_synth" / "nemotron_multilingual_hi"
SCIENCE = ROOT / "artifacts" / "l2_synth" / "nemotron_sft_vi" / "cache" / "Nemotron-Science-v1" / "MCQ.jsonl"


def stream_once(name: str):
    url = f"https://huggingface.co/datasets/{HI_REPO}/resolve/main/{name}"
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.7.1"})
    with urllib.request.urlopen(req, timeout=180) as resp:
        yield from iter_hi_lines(iter(lambda: resp.read(1 << 20), b""))


def ensure_science(path: Path) -> None:
    if path.is_file() and path.stat().st_size > 1_000_000:
        print(f"science cache {path} bytes={path.stat().st_size}", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    url = "https://huggingface.co/datasets/nvidia/Nemotron-Science-v1/resolve/main/data/MCQ.jsonl"
    part = path.with_suffix(path.suffix + ".part")
    print(f"download science {url}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "curl/8.7.1"})
    with urllib.request.urlopen(req, timeout=180) as resp, part.open("wb") as out:
        total = 0
        while True:
            chunk = resp.read(8 << 20)
            if not chunk:
                break
            out.write(chunk)
            total += len(chunk)
            if total // (256 << 20) != (total - len(chunk)) // (256 << 20):
                print(f"science download {total}", flush=True)
    part.replace(path)
    print(f"science downloaded bytes={path.stat().st_size}", flush=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--science", type=Path, default=SCIENCE)
    parser.add_argument("--only", choices=[domain for domain, _ in HI_FILES])
    parser.add_argument("--no-pilot", action="store_true")
    args = parser.parse_args()
    out_dir = args.out
    science = args.science
    selected = [item for item in HI_FILES if args.only in (None, item[0])]
    ensure_science(science)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"index science {science}", flush=True)
    started = time.time()
    index = index_science_reasoning(science) if any(domain == "stem" for domain, _ in selected) else {}
    print(f"science index rows={len(index)} seconds={time.time() - started:.1f}", flush=True)

    part = out_dir / "hi.jsonl.part"
    if part.exists():
        part.unlink()
    picker = PilotPicker()
    stats = {
        "files": {},
        "science_index": len(index),
        "joined": 0,
        "written": 0,
        "skipped": 0,
    }
    for domain, name in selected:
        domain_part = out_dir / f"{domain}.jsonl.part"
        file_stats = {"seen": 0, "written": 0, "joined": 0}
        delay = 5
        for attempt in range(5):
            file_stats = {"seen": 0, "written": 0, "joined": 0}
            print(f"stream {name} attempt {attempt + 1}", flush=True)
            try:
                with domain_part.open("w", encoding="utf-8") as out:
                    for raw in stream_once(name):
                        file_stats["seen"] += 1
                        record = pack_hi_row(raw)
                        if record is None:
                            continue
                        if domain == "stem" and attach_english_seed(record, index):
                            file_stats["joined"] += 1
                            picker.consider(record)
                        out.write(json.dumps(record, ensure_ascii=False) + "\n")
                        file_stats["written"] += 1
                        if file_stats["seen"] % 2000 == 0:
                            print(
                                f"{domain} seen={file_stats['seen']} written={file_stats['written']} joined={file_stats['joined']}",
                                flush=True,
                            )
                break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
                print(f"stream retry {name} attempt {attempt + 1}: {exc}", flush=True)
                domain_part.unlink(missing_ok=True)
                if domain == "stem":
                    picker = PilotPicker()
                time.sleep(delay)
                delay *= 2
        else:
            raise SystemExit(f"could not stream {name}")
        with part.open("a", encoding="utf-8") as dest, domain_part.open(encoding="utf-8") as src:
            for line in src:
                dest.write(line)
        domain_part.unlink()
        stats["files"][domain] = file_stats
        stats["written"] += file_stats["written"]
        stats["joined"] += file_stats["joined"]
        stats["skipped"] += file_stats["seen"] - file_stats["written"]
        print(f"file done {domain} {json.dumps(file_stats)}", flush=True)
        if domain == "stem" and not args.no_pilot:
            pilot = picker.rows()
            pilot_path = out_dir / "pilot_30.jsonl"
            pilot_path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in pilot),
                encoding="utf-8",
            )
            print(f"PILOT_READY {pilot_path} rows={len(pilot)}", flush=True)
    final = out_dir / "hi.jsonl"
    part.replace(final)
    stats["pilot_rows"] = 0 if args.no_pilot else len(picker.rows())
    (out_dir / "filter_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"FILTER_DONE {final} {json.dumps(stats)}", flush=True)


if __name__ == "__main__":
    main()
