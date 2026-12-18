"""从 Agent 的最后一条回复里找出假设卡：最后一个带 id 的 JSON 对象。找不到就不写，rsi 用默认的卡。"""
import json
import re
import sys

src, dst = sys.argv[1], sys.argv[2]
try:
    text = open(src, encoding="utf-8").read()
except OSError:
    sys.exit(0)
card = None
for m in re.finditer(r"\{[^{}]*\}", text):
    try:
        obj = json.loads(m.group(0))
    except ValueError:
        continue
    if isinstance(obj, dict) and obj.get("id"):
        card = obj
if card:
    with open(dst, "w", encoding="utf-8") as f:
        json.dump({k: str(card.get(k, "")) for k in ("id", "hypothesis", "expected")}, f, ensure_ascii=False)
