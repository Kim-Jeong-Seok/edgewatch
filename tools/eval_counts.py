"""영상 파일 전체를 GUI 와 같은 파이프라인(engine.pipeline)으로 처리해서 통과 이벤트를 CSV로 저장.

사용:  .venv/bin/python tools/eval_counts.py sample.mp4 --out results/sample_events.csv
       (설정은 gui_config.json 을 그대로 쓰고, --stride/--det-every 등으로 덮어쓸 수 있음)
처리 결과는 프레임 번호 기준 시간이라 CPU 속도와 무관하게 항상 같다.
"""
import argparse
import csv, os, sys, time
from collections import deque
import cv2

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from engine.pipeline import Pipeline  # noqa: E402
from paths import BASE as ROOT  # noqa: E402
from storage.config import apply_profile, load_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("--out", required=True)
ap.add_argument("--stride", type=int)
ap.add_argument("--det-every", type=int)
ap.add_argument("--model")
ap.add_argument("--tracker")
ap.add_argument("--start", type=float, default=0, help="시작 초")
ap.add_argument("--end", type=float, help="끝 초")
ap.add_argument("--line-m", type=float, help="카운트 선 위치(m) 덮어쓰기")
ap.add_argument("--conf", type=float, help="검출 신뢰도 문턱 덮어쓰기")
ap.add_argument("--filter", help="추론 전처리 필터, 쉼표로 (예: clahe,sharpen / none = 끔)")
args = ap.parse_args()

cfg = load_config()
# 지금 GUI 에서 고른 소스가 아니라, 평가할 영상 자신의 보정·구역 프로필을 씀 (없으면 현재 값)
src = os.path.relpath(os.path.abspath(args.video), ROOT)
cfg = apply_profile(cfg, src)
cfg["source"] = src
print("보정 프로필:", src if src in cfg.get("profiles", {}) else "(없음 — 현재 설정 사용)", cfg["calib"]["points"], flush=True)
if args.conf is not None:
    cfg["conf"] = args.conf
if args.filter is not None:
    cfg["infer_filter"] = [] if args.filter in ("", "none") else args.filter.split(",")
for k, v in (("line_m", args.line_m), ("stride", args.stride), ("det_every", args.det_every), ("model", args.model), ("tracker", args.tracker)):
    if v is not None:
        cfg[k] = v
pipe = Pipeline(cfg)
pipe.reset()
pipe.an.events = deque()  # 전체 이벤트 보관 (GUI 는 최근 50개만)

cap = cv2.VideoCapture(os.path.join(BASE, args.video) if not os.path.isabs(args.video) else args.video)
fps, total = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
stride, idx, n, t0 = cfg["stride"], -1, 0, time.time()
if args.start:
    idx = int(args.start * fps) - 1
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx + 1)
while True:
    for _ in range(stride - 1):
        cap.grab()
    ok, frame = cap.read()
    if not ok or (args.end and idx / fps > args.end):
        break
    idx += stride
    pipe.step(frame, idx / fps)
    n += 1
    if n % 1000 == 0:
        print(f"{idx}/{total} 프레임 ({idx / total:.0%}) | {n / (time.time() - t0):.1f} FPS | {pipe.an.counts}", flush=True)

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
with open(args.out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["t", "id", "cls", "dir", "sec_speed", "speed", "color", "state"], extrasaction="ignore")
    w.writeheader()
    for e in sorted(pipe.an.events, key=lambda e: e["t"]):
        w.writerow(e)
print(f"완료: {pipe.an.counts} | {n}프레임 {time.time() - t0:.0f}초 | 설정 stride={stride} det_every={cfg['det_every']} "
      f"model={cfg['model']} → {args.out}")
