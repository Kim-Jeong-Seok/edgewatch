"""웹 스레드와 처리 스레드가 공유하는 상태 (설정, 최신 화면, 통계, 구독자)."""
import copy
import json
import queue
import threading
from storage.config import GEOM_KEYS, apply_profile, deep_merge, geom_of, load_config, write_config_file


class State:
    """웹 스레드와 추론 스레드가 공유하는 상태."""

    def __init__(self):
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.cfg = load_config()
        self.cfg_version = 0
        self.paused = False
        self.reset_requested = False
        self.jpg = None       # 디버그 화면: 서버가 오버레이를 그려 넣은 JPEG
        self.jpg_raw = None   # 보기 화면(카메라 소스용): 오버레이 없는 원본 JPEG
        self.jpg_model = None # 모델 입력 화면: 모델이 실제로 받은 작은 이미지(여백 포함) + 검출 결과
        self.jpg_id = 0
        self.raw = None
        self.stats = {}
        self.clients = {"dbg": 0, "raw": 0, "model": 0}  # 스트림 시청자 수 — 없으면 그리기·인코딩을 건너뜀
        self.subs = []        # 추적 데이터(SSE) 구독자 큐
        self.geom = None      # 화면에 그릴 구역·선·격자 (원본 픽셀 좌표)

    def get_cfg(self):
        with self.lock:
            return copy.deepcopy(self.cfg), self.cfg_version

    def update_cfg(self, patch):
        with self.lock:
            cfg, prof = self.cfg, self.cfg.setdefault("profiles", {})
            geom_patch = {k: patch[k] for k in GEOM_KEYS if k in patch}
            old_src = cfg["source"]
            deep_merge(cfg, {k: v for k, v in patch.items() if k not in GEOM_KEYS and k != "profiles"})
            new_src = cfg["source"]
            if new_src != old_src:
                # 이전 영상의 보정값은 그 영상 프로필에 남기고, 새 영상 프로필을 불러옴
                prof[old_src] = {**geom_of(cfg), "inherited": prof.get(old_src, {}).get("inherited", False)}
                if new_src in prof:
                    apply_profile(cfg, new_src)
                else:  # 처음 여는 영상: 지금 값을 임시로 이어 씀 (보정을 저장하면 그 영상 것이 됨)
                    prof[new_src] = {**geom_of(cfg), "inherited": True}
            if geom_patch:
                deep_merge(cfg, geom_patch)
                prof[new_src] = {**geom_of(cfg), "inherited": False}
            self.cfg_version += 1
            write_config_file(self.cfg)
            return copy.deepcopy(self.cfg)

    def publish_jpg(self, jpg, jpg_raw, jpg_model=None):
        """렌더 스레드가 호출: 스트림용 JPEG 교체. (모델 입력 화면은 추론한 프레임에만 있어서 없으면 이전 것 유지)"""
        with self.cond:
            self.jpg, self.jpg_raw = jpg, jpg_raw
            if jpg_model is not None:
                self.jpg_model = jpg_model
            self.jpg_id += 1
            self.cond.notify_all()

    def publish(self, raw, stats, meta=None):
        """추론 스레드가 호출: 원본 프레임(스냅샷용)·통계·추적 데이터."""
        with self.cond:
            self.raw, self.stats = raw, stats
            subs = list(self.subs)
        if meta is not None:
            msg = json.dumps(meta, separators=(",", ":"))
            for q in subs:
                try:
                    q.put_nowait(msg)
                except queue.Full:  # 느린 브라우저는 오래된 것부터 버림
                    try:
                        q.get_nowait(); q.put_nowait(msg)
                    except (queue.Empty, queue.Full):
                        pass

    def set_geom(self, geom):
        with self.lock:
            self.geom = geom
            subs = list(self.subs)
        msg = json.dumps({"type": "geom", **geom}, separators=(",", ":"))
        for q in subs:
            try:
                q.put_nowait(msg)
            except queue.Full:
                pass
