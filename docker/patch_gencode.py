"""Add Blackwell (sm_100, sm_120) and a compute_120 PTX fallback to the
hard-coded gencode list of causal-conv1d 1.1.1 and mamba-ssm 1.1.1."""
import re
import sys
from pathlib import Path

path = Path(sys.argv[1])
text = path.read_text()
anchor = re.search(r'^( *)cc_flag\.append\("arch=compute_90,code=sm_90"\)\n', text, re.M)
if anchor is None:
    sys.exit(f"{path}: compute_90 gencode line not found")
indent = anchor.group(1)
extra = "".join(
    f'{indent}cc_flag.append("-gencode")\n{indent}cc_flag.append("{code}")\n'
    for code in ("arch=compute_100,code=sm_100", "arch=compute_120,code=sm_120", "arch=compute_120,code=compute_120")
)
path.write_text(text[: anchor.end()] + extra + text[anchor.end():])
print(f"{path}: added sm_100, sm_120, compute_120")
