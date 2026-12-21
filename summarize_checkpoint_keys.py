import re
from collections import Counter

from safetensors import safe_open

patterns = Counter()

checkpoint = "smolvlm2-500M-weights/model.safetensors"

with safe_open(checkpoint, framework="pt", device="cpu") as weights:
    for key in weights.keys():
        pattern = re.sub(r"\.\d+\.", ".N.", key)
        patterns[pattern] += 1

for pattern, count in sorted(patterns.items()):
    print(f"{count:3d}  {pattern}")
