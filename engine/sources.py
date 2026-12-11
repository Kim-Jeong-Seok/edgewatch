"""영상 소스: 파일 목록, 파일·USB 카메라·실시간 CCTV 열기."""
import os
import cv2
from engine import its_cctv
from paths import BASE


VIDEO_EXT = (".mp4", ".avi", ".mkv", ".mov", ".m4v")
_video_meta = {}


def list_sources():
    """선택 가능한 영상 파일: 프로젝트 폴더와 videos/ 폴더. (결과물인 result*.mp4 도 포함)"""
    out = []
    for d in (BASE, os.path.join(BASE, "videos")):
        if not os.path.isdir(d):
            continue
        for name in sorted(os.listdir(d)):
            p = os.path.join(d, name)
            if not name.lower().endswith(VIDEO_EXT) or not os.path.isfile(p):
                continue
            rel = os.path.relpath(p, BASE)
            key = (rel, os.path.getmtime(p))
            if key not in _video_meta:  # 길이·해상도는 파일이 바뀔 때만 다시 읽음
                cap = cv2.VideoCapture(p)
                fps = cap.get(cv2.CAP_PROP_FPS) or 0
                n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
                _video_meta[key] = {"w": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "h": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                                    "fps": round(fps, 1), "duration": round(n / fps, 1) if fps else None}
                cap.release()
            out.append({"path": rel, "size_mb": round(os.path.getsize(p) / 2**20, 1), **_video_meta[key]})
    return out


def open_source(src):
    if its_cctv.is_cctv(src):  # 실시간 CCTV: 읽기 스레드가 실시간 속도로 최신 프레임만 넘겨줌
        cap = its_cctv.LiveCapture(src)
        return cap, False, cap.fps
    cap = cv2.VideoCapture(int(src) if str(src).isdigit() else os.path.join(BASE, src))
    is_file = not str(src).isdigit()
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    return cap, is_file, fps
