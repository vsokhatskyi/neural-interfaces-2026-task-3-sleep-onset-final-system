"""Compare a retrain of S15 with the files behind the uploaded entry (reference/S15.sha256).

    .venv/bin/python scripts/check_reference.py [--cache cache] [--runs runs] [--package submissions/S15_retrain]

Checks the window cache (cache/X.npy), the 72 member files of the 24 networks (each run's
all/weights_b.pt, all/weights_a.pt, all/norm.pt) and the pooled weights.pt of the package. Files that do
not exist are reported as missing (e.g. only some networks were trained). Exit code 0 when every file
exists and matches.

On the GPU model, driver and torch build that trained S15 (RTX 2080 SUPER, driver 580.178.04, torch
2.14.1+cu130) every file matches. Elsewhere the cache still matches (it is a plain copy of the release),
while the networks differ like networks of another seed (README.md, "Reproducibility").
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", default="cache", help="window cache directory (default cache/)")
    ap.add_argument("--runs", default="runs", help="root of the training runs (default runs/)")
    ap.add_argument("--package", default="submissions/S15_retrain", help="package directory holding weights.pt")
    ap.add_argument("--reference", default=str(ROOT / "reference" / "S15.sha256"))
    args = ap.parse_args()
    prefix = {"cache": Path(args.cache), "runs": Path(args.runs), "submissions/S15": Path(args.package)}

    equal = differ = missing = 0
    for line in Path(args.reference).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        want, ref = line.split(maxsplit=1)
        for p, local in prefix.items():
            if ref.startswith(p + "/"):
                path = local / ref[len(p) + 1:]
                break
        else:
            raise ValueError(f"unknown path in the reference list: {ref}")
        if not path.exists():
            missing += 1
            status = "missing"
        elif sha256(path) == want:
            equal += 1
            status = "equal"
        else:
            differ += 1
            status = "DIFFERENT"
        print(f"  {status:<9} {path}")
    total = equal + differ + missing
    print(f"reference/S15.sha256: {equal} of {total} files equal, {differ} different, {missing} missing")
    if equal == total:
        print("bit-identical to the uploaded S15 (window cache, 24 networks, pooled weights.pt)")
    elif differ:
        print("not bit-identical: expected on hardware other than the RTX 2080 SUPER / driver 580 / torch "
              "2.14.1+cu130 that trained S15 (a retrain elsewhere is a new draw of the same model)")
    return 0 if equal == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
