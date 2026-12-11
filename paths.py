"""프로젝트 경로 — 설정·데이터·영상·모델 위치의 기준."""
import os


BASE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(BASE, "models")  # 감지 모델(NCNN 폴더, .pt) — 설정에는 폴더 이름만 저장
