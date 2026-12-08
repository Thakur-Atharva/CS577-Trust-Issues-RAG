"""Download the two datasets (called by setup.sh).

- RAMDocs (HanNight/RAMDocs, 500 questions) from the Hugging Face Hub, into the Hugging Face cache.
- NatConfQA (ContraQA v1.0, about 25 MB) from GitHub at a fixed commit, into data/raw/natconfqa/ContraQA.json.
"""

import hashlib
import urllib.request
from pathlib import Path

NATCONFQA_URL = ("https://raw.githubusercontent.com/EN555/ContraQA/"
                 "71864ed8d3913b879e9032755458cd411084c6b5/data/v1.0/ContraQA.json")
NATCONFQA_PATH = Path("data/raw/natconfqa/ContraQA.json")
NATCONFQA_SHA256 = "49829eae8af04be047bbad8fbfa3ad2dbb3bde026ef3d26c6c0768bf82b7ae60"


def main():
    from trust_issues.data import load_natconfqa, load_ramdocs

    examples, _ = load_ramdocs()
    print(f"RAMDocs: {len(examples)} questions")

    if not NATCONFQA_PATH.exists():
        NATCONFQA_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = NATCONFQA_PATH.with_suffix(".part")
        urllib.request.urlretrieve(NATCONFQA_URL, tmp)
        tmp.rename(NATCONFQA_PATH)
    digest = hashlib.sha256(NATCONFQA_PATH.read_bytes()).hexdigest()
    if digest != NATCONFQA_SHA256:
        raise SystemExit(f"{NATCONFQA_PATH} has sha256 {digest}, not the file we used ({NATCONFQA_SHA256}); "
                         f"delete it and run again")
    examples, _, _ = load_natconfqa()
    print(f"NatConfQA: {len(examples)} yes/no questions")


if __name__ == "__main__":
    main()
