#!/usr/bin/env python3
"""Fetch opt-in, checksum-pinned, openly licensed validation assets.

No inference services, API keys, private fixtures, or music are required.
The destination is explicitly supplied; nothing is downloaded during self-tests.
"""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs" / "validation" / "fixtures.json"


def fetch(out_dir: Path) -> None:
    assets = json.loads(MANIFEST.read_text(encoding="utf-8"))["assets"]
    for asset in assets:
        path = out_dir / asset["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == asset["sha256"]:
            print(f"VERIFIED {asset['path']}")
            continue
        request = Request(asset["url"], headers={"User-Agent": "ai-game-assets-validation/1.0"})
        with urlopen(request, timeout=60) as response:
            data = response.read(asset["size"] + 1)
        if len(data) != asset["size"] or hashlib.sha256(data).hexdigest() != asset["sha256"]:
            raise RuntimeError(f"Source changed or download incomplete: {asset['path']}. Do not update its hash without reviewing provenance.")
        temp = path.with_suffix(path.suffix + ".part")
        temp.write_bytes(data)
        temp.replace(path)
        print(f"DOWNLOADED AND VERIFIED {asset['path']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    fetch(parser.parse_args().out_dir)
