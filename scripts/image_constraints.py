"""Regenerate the `constraint-dependencies` block of pyproject.toml from the
worker-image freeze (env/worker-image-v3.freeze.txt), so that every package
the image carries resolves to the image's exact version in our venvs.

    python scripts/image_constraints.py && uv lock && uv sync --extra cpu
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "env" / "worker-image-v3.freeze.txt"
PYPROJECT = ROOT / "pyproject.toml"
# CUDA/torch wheels come from the cpu/gpu extras; build tools are not runtime.
SKIP = re.compile(r"^(torch|torchvision|torchaudio|triton|nvidia-.*|cuda-.*|pip|setuptools)$")
BEGIN, END = "# >>> image constraints (generated)", "# <<< image constraints"

pins = []
for line in FREEZE.read_text().splitlines():
    line = line.strip()
    if not line or line[0] in "#=" or "==" not in line:
        continue
    name, version = line.split("==", 1)
    if SKIP.match(name.lower().replace("_", "-")):
        continue
    pins.append(f'    "{name}=={version.split("+")[0]}",')

block = "\n".join([BEGIN, "constraint-dependencies = [", *pins, "]", END])
text = PYPROJECT.read_text()
if BEGIN in text:
    text = re.sub(re.escape(BEGIN) + r".*?" + re.escape(END), block, text, flags=re.DOTALL)
else:
    text = text.replace("[tool.uv]\n", "[tool.uv]\n" + block + "\n", 1)
PYPROJECT.write_text(text)
print(f"{len(pins)} image pins written to {PYPROJECT.name}")
