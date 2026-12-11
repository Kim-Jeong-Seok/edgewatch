"""설정 파일(gui_config.json): 기본값, 영상별 보정 프로필, 원자적 저장·백업 복구."""
import copy
import json
import os
import time
from paths import BASE


CONFIG_PATH = os.path.join(BASE, "gui_config.json")

DEFAULT_CONFIG = {
    "source": "clip.mp4",              # 파일 이름 또는 카메라 번호("0")
    "pack": "traffic",                 # 용도 모듈 (packs/<이름>/pack.yaml) — 모델·클래스·분석기·경보 규칙 묶음
    "model": "yolo11n_192x320_ncnn_model",
    "tracker": "trackers/bytetrack_tuned.yaml",
    "stride": 2,                       # N프레임마다 1장만 읽음 (나머지는 버림)
    "det_every": 2,                    # 읽은 프레임 중 N장마다 1번 추론, 나머지는 칼만 예측
    "conf": 0.1,                       # 낮게 둬야 ByteTrack 2단계(저신뢰 검출로 트랙 유지)가 동작
    "realtime": True,                  # 파일 소스를 실제 재생 속도보다 빠르게 처리하지 않음
    "infer_crop": True,                # 감지 구역 주변만 잘라서 추론 (같은 비용으로 구역 안 해상도↑, 적응형)
    "infer_filter": [],                # 추론 전처리 필터 (engine/preprocess.py): clahe, clahe_dark, sharpen, gray — 빈 목록이면 끔
    "calib": {
        # 도로 위 사각형 4점(이미지 픽셀): 가까운 왼쪽, 가까운 오른쪽, 먼 오른쪽, 먼 왼쪽
        "points": [[512, 700], [1212, 700], [925, 470], [462, 470]],
        "width_m": 6.0,                # 가까운 왼쪽 ↔ 가까운 오른쪽 실제 거리
        "length_m": 8.0,               # 가까운 변 ↔ 먼 변 실제 거리
    },
    "zone": {"near_m": 0.0, "far_m": 8.0, "margin_m": 0.5},  # 감지 구역 (가까운 변 기준 거리)
    "line_m": 2.0,                     # 카운트 선 위치 (가까운 변 기준 거리)
    "speed_lines": [1.0, 6.0],         # 구간 속도: 두 선(A, B)을 지나는 시간 차로 속도 계산 (m)
    "show_grid": True,
    "stream_width": 1280,              # 브라우저로 보내는 영상 가로 크기(px). 작을수록 인코딩·디코딩 부담↓
    "jpeg_quality": 80,                # 스트림 JPEG 품질(30~95). 높을수록 선명하지만 전송량↑
    "ncnn_threads": 3,                 # 4코어 중 1개는 디코딩·웹·브라우저 몫으로 남김 (4면 간섭에 매우 약함)
    # 차량 상태: 주행 / 서행(slow_kmh 미만) / 일시정지(멈춘 지 halt_s 초 이하, 신호·보행자·정체로 잠깐 멈춤)
    #           / 정차(halt_s 초과 ~ park_s 이하) / 주차(park_s 초과, 도로교통법 제2조 5분)
    "vehicle_state": {"slow_kmh": 15.0, "stop_kmh": 3.0, "halt_s": 10, "park_s": 300},
}
RESTART_KEYS = ("pack", "model", "source", "stride", "tracker", "ncnn_threads")  # 바뀌면 처음부터 다시 시작


GEOM_KEYS = ("calib", "zone", "line_m", "speed_lines")  # 영상(카메라 시점)마다 따로 저장하는 보정·구역 설정


def geom_of(cfg):
    return copy.deepcopy({k: cfg[k] for k in GEOM_KEYS})


def load_config():
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    saved = read_config_file()
    if saved:
        deep_merge(cfg, saved)
    # 영상별 보정 프로필: {"영상 경로": {calib, zone, line_m, speed_lines, inherited}}
    # inherited=True 는 그 영상에서 아직 보정을 저장한 적 없이 다른 영상 값을 임시로 쓰는 중이라는 뜻
    prof = cfg.setdefault("profiles", {})
    if cfg["source"] not in prof:
        prof[cfg["source"]] = {**geom_of(cfg), "inherited": False}
    return apply_profile(cfg, cfg["source"])


def read_config_file(path=None):
    """저장된 설정 읽기. 파일이 깨졌으면(저장 중 전원이 꺼지는 등) 직전 백업(.bak)에서 읽고, 깨진 파일은 따로 보관."""
    path = path or CONFIG_PATH
    for p in (path, path + ".bak"):
        if not os.path.exists(p):
            continue
        try:
            with open(p, encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                raise ValueError("설정이 객체가 아님")
        except (OSError, ValueError) as e:
            bad = f"{p}.broken-{time.strftime('%Y%m%d_%H%M%S')}"
            try:
                os.replace(p, bad)
            except OSError:
                bad = "(옮기지 못함)"
            print(f"설정 파일이 깨져 있어요: {p} ({e}) → {bad} 로 옮기고 백업에서 불러옴", flush=True)
            continue
        if p != path:
            print(f"설정을 백업 파일에서 불러왔어요: {p}", flush=True)
        return data
    return None


def write_config_file(cfg, path=None):
    """원자적 저장: 임시 파일에 다 쓰고 디스크에 확실히 기록한 뒤 한 번에 바꿔치기.
    도중에 전원이 꺼져도 예전 파일이나 새 파일 중 하나는 온전히 남음. 바꾸기 전 파일은 .bak 으로 보관."""
    path = path or CONFIG_PATH
    tmp = f"{path}.tmp-{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    if os.path.exists(path):
        try:  # 지금 파일이 온전할 때만 백업으로 (깨진 걸 백업으로 덮지 않게)
            with open(path, encoding="utf-8") as f:
                json.load(f)
            os.replace(path, path + ".bak")
        except (OSError, ValueError):
            pass
    os.replace(tmp, path)
    try:  # 디렉터리 항목(이름 바꾸기)까지 디스크에 기록
        fd = os.open(os.path.dirname(path) or ".", os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def apply_profile(cfg, source):
    """cfg 의 보정·구역 값을 source 영상의 프로필로 바꿔 끼운다 (프로필이 없으면 그대로)."""
    p = cfg.get("profiles", {}).get(source)
    if p:
        for k in GEOM_KEYS:
            if k in p:
                cfg[k] = copy.deepcopy(p[k])
    return cfg


def deep_merge(dst, src):
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            deep_merge(dst[k], v)
        else:
            dst[k] = v
    return dst
