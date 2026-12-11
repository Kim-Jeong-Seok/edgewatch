"""정답(ground truth) CSV 와 통과 이벤트를 비교해서 정밀도·재현율·F1 을 계산.

정답 CSV 형식:  t,dir,note   (dir = approach | away | ignore)
- ignore 행은 채점하지 않고, 그 근처(±tol) 이벤트는 오탐으로 치지 않는다.
- 매칭: 정답 1대 ↔ 이벤트 1개, 시각 차 ±tol 초 안에서 같은 방향을 우선.

영상 파일 X.mp4 의 정답은 results/X_gt.csv 에 둔다. (GUI 의 F1 카드와 tools/compare_gt.py 가 같이 씀)
"""
import csv
import math
import os

TOL = 1.5


def gt_path_for(base, source):
    """영상 경로에 대응하는 정답 파일 경로 (없으면 None)."""
    stem = os.path.splitext(os.path.basename(str(source)))[0]
    for p in (os.path.join(base, "results", f"{stem}_gt.csv"),
              os.path.join(os.path.dirname(os.path.join(base, str(source))), f"{stem}_gt.csv")):
        if os.path.isfile(p):
            return p
    return None


def load_gt(path):
    with open(path, encoding="utf-8") as f:
        return [{"t": float(r["t"]), "dir": r["dir"].strip(), "note": r.get("note", "")} for r in csv.DictReader(f)]


def score(gt, events, now=None, since=None, tol=TOL):
    """now(영상 초)까지 확정된 것만 채점. now=None 이면 전체.
    since: 집계를 시작한 영상 시각 (중간에 초기화했을 때). 그 직후 tol 초는 채점하지 않음.

    - 정답은 now - tol 이전 것만 (뒤쪽은 아직 이벤트가 올 수 있음)
    - 매칭 안 된 이벤트는 now - tol 이전 것만 오탐으로 침
    """
    now = math.inf if now is None else now
    lo = -math.inf if since is None else since + tol
    ign = [g["t"] for g in gt if g["dir"] == "ignore"]
    G = sorted((g for g in gt if g["dir"] != "ignore" and lo <= g["t"] <= now - tol), key=lambda g: g["t"])
    E = [e for e in events if not any(abs(float(e["t"]) - t) <= tol for t in ign)]

    used, pairs = set(), []
    for g in G:
        cands = [(abs(float(e["t"]) - g["t"]), i) for i, e in enumerate(E)
                 if i not in used and abs(float(e["t"]) - g["t"]) <= tol]
        same = [c for c in cands if E[c[1]]["dir"] == g["dir"]]
        pick = min(same or cands, default=None)
        if pick:
            used.add(pick[1])
        pairs.append((g, E[pick[1]] if pick else None))

    tp = sum(1 for g, e in pairs if e and e["dir"] == g["dir"])
    wrong_dir = [(g, e) for g, e in pairs if e and e["dir"] != g["dir"]]
    missed = [g for g, e in pairs if e is None]
    extra = [e for i, e in enumerate(E) if i not in used and lo <= float(e["t"]) <= now - tol]

    n_pred = tp + len(wrong_dir) + len(extra)
    p = tp / n_pred if n_pred else None
    r = tp / len(G) if G else None
    f1 = (2 * p * r / (p + r) if (p + r) > 0 else 0.0) if p is not None and r is not None else None
    return {"gt": len(G), "pred": n_pred, "tp": tp, "wrong_dir": wrong_dir, "missed": missed, "extra": extra,
            "precision": p, "recall": r, "f1": f1}
