"""Build a standalone research dashboard from the original JSON model outputs."""
from pathlib import Path
import json
root = Path(__file__).resolve().parent
data = {p.stem: json.loads(p.read_text()) for p in sorted((root / "out").glob("*.json"))}
template = (root / "dashboard.template.html").read_text()
output = template.replace("__DATA__", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
(root / "index.html").write_text(output, encoding="utf-8")
print(f"Generated index.html ({len(output):,} characters; {len(data)} datasets)")
