"""감지 모델 준비: YOLO 가중치(.pt)를 프로그램이 쓰는 NCNN 형식으로 변환 → models/ 에 저장.

사용:  .venv/bin/python tools/export_model.py                     → models/yolo11n_192x320_ncnn_model/  (기본 COCO 모델, 처음 한 번 자동 다운로드)
       .venv/bin/python tools/export_model.py 288 480             → models/yolo11n_288x480_ncnn_model/  (더 정확, 더 느림)
       .venv/bin/python tools/export_model.py 192 320 --weights best.pt --name flood
                                                                  → models/flood_192x320_ncnn_model/   (파인튜닝한 모델 → 팩에서 씀)
크기는 32의 배수. 변환된 폴더는 GUI 의 모델 목록에 자동으로 나타난다. 클래스 이름은 모델 안(metadata.yaml)에 같이 저장된다.
"""
import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paths import MODELS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("h", type=int, nargs="?", default=192)
ap.add_argument("w", type=int, nargs="?", default=320)
ap.add_argument("--weights", default="yolo11n.pt", help="변환할 .pt (기본: COCO YOLO11n)")
ap.add_argument("--name", help="결과 폴더 이름 앞부분 (기본: 가중치 파일 이름)")
a = ap.parse_args()
if a.h % 32 or a.w % 32:
    sys.exit("크기는 32의 배수여야 해요")

weights = os.path.abspath(a.weights) if os.path.exists(a.weights) else a.weights  # 없으면 ultralytics 가 기본 모델 이름으로 받음
name = a.name or os.path.splitext(os.path.basename(a.weights))[0]
os.makedirs(MODELS, exist_ok=True)
os.chdir(MODELS)  # 기본 가중치(yolo11n.pt)와 변환 결과가 models/ 에 생기게
from ultralytics import YOLO  # noqa: E402

model = YOLO(weights)
if model.task != "detect":
    sys.exit(f"감지(detect) 모델만 쓸 수 있어요 (이 모델: {model.task})")
out = model.export(format="ncnn", imgsz=(a.h, a.w))
dst = os.path.join(MODELS, f"{name}_{a.h}x{a.w}_ncnn_model")
if os.path.abspath(out) != dst:
    shutil.rmtree(dst, ignore_errors=True)  # 같은 이름·크기로 다시 만들 때만 지움
    shutil.move(out, dst)
print("완료:", os.path.relpath(dst, os.path.dirname(MODELS)), "· 클래스:", ", ".join(model.names.values()))
