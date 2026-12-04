"""Write docs/REFERENCE.md from the comments and signatures in the GLSL library."""
import re
from pathlib import Path
root = Path(__file__).resolve().parent.parent
sig = re.compile(r"^(float|vec2|vec3|vec4|Field|Material|void|CurveHit|SweepFrame|ScatterHit|mat2)\s+(\w+)\s*\(([^)]*)\)\s*\{")
out = ["# Forge library reference", "", "Generated from `lib/forge.glsl` and `lib/crane_sdf.glsl`. Read those files for the code.", ""]
for name, title in (("forge.glsl", "Forge library"), ("crane_sdf.glsl", "Core shapes, operators, noise and cell patterns (Keenan Crane, CC0)")):
    out += [f"## {title}", ""]
    comment = []
    for line in (root / "lib" / name).read_text().splitlines():
        s = line.strip()
        if s.startswith("// ----"):
            out += ["", "### " + s.strip("/- ").strip().capitalize(), ""]; comment = []
        elif s.startswith("//"):
            comment.append(s[2:].strip())
        else:
            m = sig.match(line)
            if m and not m.group(2).startswith("_"):
                doc = " ".join(comment)
                out.append(f"- `{m.group(1)} {m.group(2)}({m.group(3).strip()})`" + (f": {doc}" if doc else ""))
            if s.startswith("struct"):
                out.append(f"- `{s}`" + (": " + " ".join(comment) if comment else ""))
            comment = []
    out.append("")
(root / "docs" / "REFERENCE.md").write_text("\n".join(out))
