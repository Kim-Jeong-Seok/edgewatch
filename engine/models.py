"""감지 모델(NCNN)·추적기 설정 목록과 로딩 옵션."""
import glob
import os
import yaml
from paths import BASE, MODELS


def set_ncnn_threads(n):
    """ultralytics 가 NCNN 모델을 로드할 때 쓰는 ncnn.Net 에 스레드 수를 미리 넣어 둔다.
    (로드 후에 바꾸면 conv 레이어는 로드 시점 값을 그대로 씀)"""
    import ncnn
    base = getattr(ncnn, "_OrigNet", ncnn.Net)
    ncnn._OrigNet = base

    class Net(base):
        def __init__(self):
            super().__init__()
            self.opt.num_threads = n

    ncnn.Net = Net


def model_imgsz(path):
    """모델 입력 크기 (높이, 너비) — 내보낼 때 정한 값 (metadata.yaml). 없으면 192x320."""
    try:
        with open(os.path.join(MODELS, path, "metadata.yaml"), encoding="utf-8") as f:
            sz = yaml.safe_load(f).get("imgsz")
        if isinstance(sz, int):
            return sz, sz
        return int(sz[0]), int(sz[1])
    except (OSError, TypeError, ValueError, IndexError):
        return 192, 320


def model_names(path):
    """모델이 아는 클래스 {번호: 이름} (metadata.yaml). 파인튜닝한 모델도 내보낼 때 이름이 같이 저장됨."""
    try:
        with open(os.path.join(MODELS, path, "metadata.yaml"), encoding="utf-8") as f:
            names = yaml.safe_load(f).get("names") or {}
        return {int(k): str(v) for k, v in names.items()}
    except (OSError, AttributeError, TypeError, ValueError):
        return {}


def list_models():
    out = []
    for d in sorted(glob.glob(os.path.join(MODELS, "*ncnn_model"))):
        try:
            with open(os.path.join(d, "metadata.yaml"), encoding="utf-8") as f:
                imgsz = yaml.safe_load(f).get("imgsz")
        except OSError:
            imgsz = None
        out.append({"path": os.path.basename(d), "imgsz": "x".join(map(str, imgsz)) if imgsz else None})
    return out


def list_trackers():
    names = ["bytetrack.yaml"]  # ultralytics 기본값
    names += [os.path.relpath(p, BASE) for p in sorted(glob.glob(os.path.join(BASE, "trackers", "*.yaml")))]
    return names
