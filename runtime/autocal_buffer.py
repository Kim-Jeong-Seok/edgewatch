"""자동 보정 재료 수집 (배경 프레임 + 차량 궤적)."""
from collections import deque
import threading
from core.vehicles import VEHICLES


class AutoCalBuffer:
    """자동 보정 재료: 차를 지울 배경 프레임 + 차량 궤적. 처리 중 계속 조금씩 모음 (소스가 바뀌면 비움)."""
    FRAMES = 20          # 배경용 프레임 수 (원본 크기, 약 55MB 이하)
    FRAME_EVERY = 3.0    # 영상 시각 기준 몇 초마다 1장
    MAX_TRACKS = 400

    def __init__(self):
        self.lock = threading.Lock()
        self.clear(None)

    def clear(self, src):
        self.src, self.frames, self.tracks, self.t_frame = src, deque(maxlen=self.FRAMES), {}, None

    def feed(self, src, frame, det, t):
        with self.lock:
            if src != self.src:
                self.clear(src)
            if self.t_frame is None or abs(t - self.t_frame) >= self.FRAME_EVERY:
                self.frames.append(frame.copy())
                self.t_frame = t
            if det is None or not len(det):
                return
            for tid, b, c in zip(det.tracker_id.tolist(), det.xyxy.tolist(), det.class_id.tolist()):
                tr = self.tracks.get(tid)
                if tr is None:
                    if len(self.tracks) >= self.MAX_TRACKS:  # 가장 오래된 궤적부터 버림
                        self.tracks.pop(next(iter(self.tracks)))
                    tr = self.tracks[tid] = {"cls": VEHICLES.get(c, str(c)), "votes": {}, "pts": []}
                nm = VEHICLES.get(c, str(c))
                tr["votes"][nm] = tr["votes"].get(nm, 0) + 1
                tr["cls"] = max(tr["votes"], key=tr["votes"].get)  # 다수결 (승용차 폭으로 축척을 잡으므로)
                if len(tr["pts"]) < 300:
                    tr["pts"].append([t] + [round(v, 1) for v in b])

    def snapshot(self):
        with self.lock:
            return self.src, list(self.frames), [dict(cls=v["cls"], pts=list(v["pts"])) for v in self.tracks.values() if len(v["pts"]) >= 4]
