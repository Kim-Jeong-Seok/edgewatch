"""통과 이벤트 CSV 를 정답 CSV 와 비교 (같은 방향 + 시각 차 ±1.5초 안에서 1:1 매칭).

사용:  python3 tools/compare_gt.py results/sample_gt.csv results/sample_events_final.csv
채점 규칙은 core/scoring.py 참고 (대시보드의 F1 카드도 같은 코드를 씀).
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.scoring import load_gt, score  # noqa: E402

gt = load_gt(sys.argv[1])
ev = list(csv.DictReader(open(sys.argv[2], encoding="utf-8")))
s = score(gt, ev)
pct = lambda v: "-" if v is None else f"{v:.1%}"

print(f"정답 {s['gt']}대 | 검출 이벤트 {s['pred']}개")
print(f"  맞음(방향까지) {s['tp']}  | 방향 틀림 {len(s['wrong_dir'])} | 놓침 {len(s['missed'])} | 오탐·중복 {len(s['extra'])}")
print(f"  재현율(recall) {pct(s['recall'])} | 정밀도(precision) {pct(s['precision'])} | F1 {pct(s['f1'])}")
for d in ("approach", "away"):
    g_n = sum(1 for g in gt if g["dir"] == d)
    e_n = sum(1 for e in ev if e["dir"] == d)
    print(f"  {d:8}: 정답 {g_n} / 검출 {e_n}")
for g in s["missed"]:
    print(f"  [놓침]  {g['t']:6.1f}s {g['dir']:8} {g['note']}")
for g, e in s["wrong_dir"]:
    print(f"  [방향]  {g['t']:6.1f}s 정답 {g['dir']} ↔ 검출 {e['dir']} ({g['note']})")
for e in s["extra"]:
    print(f"  [오탐]  {float(e['t']):6.1f}s {e['dir']:8} id={e['id']} cls={e['cls']}")
