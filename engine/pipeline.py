"""프레임 처리 파이프라인: YOLO 감지 + ByteTrack 추적(+사이 프레임 예측) → 팩이 정한 분석기로 전달."""
import os
import time
from ultralytics import YOLO
from ultralytics.engine.results import Boxes
from ultralytics.trackers.basetrack import TrackState
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace
from ultralytics.utils import YAML
from ultralytics.utils.checks import check_yaml
import numpy as np
import supervision as sv
import engine.tracker_patch  # noqa: F401  (ByteTrack 보정 적용)
from engine.filters import OneEuro
from engine.models import model_imgsz, set_ncnn_threads
from engine.packs import load_pack
from engine.preprocess import InferFilter, resize_like_letterbox
from paths import BASE, MODELS


def empty_detections():
    return sv.Detections(xyxy=np.zeros((0, 4), np.float32), class_id=np.zeros(0, int),
                         confidence=np.zeros(0, np.float32), tracker_id=np.zeros(0, int))


class Pipeline:
    """검출 프레임은 YOLO+ByteTrack, 그 사이 프레임은 칼만 상태로 박스를 예측."""

    def __init__(self, cfg, pack=None):
        # 팩(용도 모듈): 어떤 클래스를 받아서 어떤 분석기로 판단할지. 베이스(이 파이프라인)는 팩과 상관없이 같음
        self.pack = pack or load_pack(cfg.get("pack", "traffic"))
        self.model_path = cfg["model"]
        self.threads = int(cfg.get("ncnn_threads", 3))
        set_ncnn_threads(self.threads)
        self.model = YOLO(os.path.join(MODELS, self.model_path), task="detect")
        self.imgsz = model_imgsz(self.model_path)  # (높이, 너비) — 디버그 화면을 이 해상도로 보여줌
        self.names = self.pack.names_for(self.model_path)          # 클래스 번호 → 키
        self.class_ids = self.pack.class_filter(self.model_path)   # 모델에서 받을 클래스 (None = 전부)
        self.an = self.pack.make_analyzer(cfg, self.names)
        self.configure(cfg)
        self.k = 0  # 처리한 프레임 수

    def configure(self, cfg):
        """모델 재로딩 없이 바꿀 수 있는 설정 반영."""
        t = cfg["tracker"]
        self.tracker = os.path.join(BASE, t) if os.path.exists(os.path.join(BASE, t)) else t
        self.conf = float(cfg["conf"])
        self.det_every = max(1, int(cfg["det_every"]))
        self.crop_on = bool(cfg.get("infer_crop", True))
        self.infer_filter = InferFilter(cfg.get("infer_filter") or [])  # 추론 전처리 (빈 목록이면 기존과 같음)
        self.an.set_geometry(cfg)
        self._crop_base = None  # 구역이 바뀌면 다시 계산

    RAW_BOXES = True  # 실제 검출 박스 사용 (False 면 예전처럼 칼만 박스 — 비교용)

    # 박스 안정화: 폭·높이에 트랙별 1€ 필터. 위치(가운데 x, 아래 y = 바퀴)는 검출값 그대로 — 화면 좌표에서 위치를 거르면
    # 다가오는 차는 픽셀 속도가 계속 빨라져 뒤처짐. 위치 떨림은 도로 좌표(m)에서 물리 게이트·필터로 거름.
    # 단위 px. 크기가 거의 안 변할 땐(정속·멀리) 0.4Hz 로 꽉 잡고, 빠르게 커지면(가까이 다가옴) 컷오프를 올려 바로 따라감
    BOX_SMOOTH = True
    BOX_EURO = (0.4, 0.02, 1.0)   # min_cutoff(Hz), beta, d_cutoff(Hz)
    BOX_GATE = 0.35  # 필터 값과 검출 크기가 35% 넘게 다르면(ID 바뀜 등) 검출값으로 새로 시작

    def _stabilize(self, det, t):
        """검출 박스 크기의 프레임마다 떨림을 줄임. 화면·추론 영역 경계에 닿은(잘린) 박스는 크기가 실제로 급변하므로 검출값을 그대로 따라감."""
        rx0, ry0, rx1, ry1 = self.crop_used or (0, 0) + tuple(self.frame_wh)
        out = det.xyxy.copy()
        alive = set()
        for i, (tid, b) in enumerate(zip(det.tracker_id.tolist(), det.xyxy)):
            alive.add(tid)
            cx, by, bw, bh = (b[0] + b[2]) / 2, b[3], b[2] - b[0], b[3] - b[1]
            clipped = b[0] <= rx0 + 3 or b[2] >= rx1 - 3 or b[3] >= ry1 - 3 or b[1] <= ry0 + 3
            st = self.box_state.get(tid)
            if st is None or clipped or t - st["t"] > 1.0 or abs(st["fw"].x - bw) > self.BOX_GATE * bw or abs(st["fh"].x - bh) > self.BOX_GATE * bh:
                st = self.box_state[tid] = {"fw": OneEuro(*self.BOX_EURO), "fh": OneEuro(*self.BOX_EURO), "t": t}
                st["fw"](float(bw), t), st["fh"](float(bh), t)
                continue
            w2, h2 = st["fw"](float(bw), t), st["fh"](float(bh), t)
            st["t"] = t
            out[i] = [cx - w2 / 2, by - h2, cx + w2 / 2, by]
        for tid in [k for k, v in self.box_state.items() if k not in alive and t - v["t"] > 2.0]:
            del self.box_state[tid]
        fw, fh = self.frame_wh
        return np.clip(out, [0, 0, 0, 0], [fw, fh, fw, fh]).astype(np.float32)

    def _new_tracker(self):
        """ByteTrack 을 직접 만들어 씀 (크롭 위치가 바뀌어도 트래커는 항상 원본 좌표로 동작하게)."""
        return BYTETracker(args=IterableSimpleNamespace(**YAML.load(check_yaml(self.tracker))))

    # 크롭 여유: 구역 바깥 상자 크기 대비 (왼쪽, 위, 오른쪽, 아래). 위쪽(먼 곳)은 다가오는 차를 미리 잡도록 넉넉히.
    CROP_MARGIN = (0.25, 0.6, 0.25, 0.25)
    CROP_FULL_RATIO = 0.8  # 크롭이 화면의 80% 넘게 차지하면 그냥 전체 화면

    def _crop_rect(self, frame):
        """이번 추론에 쓸 영역 (x0, y0, x1, y1). 구역 + 여유 + 그 근처 차량 전체를 담고, 모델 입력 비율에 맞춤."""
        h, w = frame.shape[:2]
        if self._crop_base is None or self._crop_base[0] != (w, h, self.an.geom_ver):
            z = np.asarray(self.an.zone_poly, np.float64)
            (zx0, zy0), (zx1, zy1) = z.min(0), z.max(0)
            zw, zh = zx1 - zx0, zy1 - zy0
            ml, mt, mr, mb = self.CROP_MARGIN
            self._crop_base = ((w, h, self.an.geom_ver), (zx0 - zw * ml, zy0 - zh * mt, zx1 + zw * mr, zy1 + zh * mb))
        x0, y0, x1, y1 = self._crop_base[1]
        if self.last_det is not None:  # 적응형: 영역에 걸친 차는 통째로 담아 박스가 잘리지 않게
            for bx0, by0, bx1, by1 in self.last_det.xyxy:
                if bx1 > x0 and bx0 < x1 and by1 > y0 and by0 < y1:
                    pw, ph = (bx1 - bx0) * 0.15, (by1 - by0) * 0.15
                    x0, y0, x1, y1 = min(x0, bx0 - pw), min(y0, by0 - ph), max(x1, bx1 + pw), max(y1, by1 + ph)
        mh, mw = self.imgsz
        cw, ch = x1 - x0, y1 - y0
        if cw / max(ch, 1) < mw / mh:  # 모델 입력 비율(320:192)에 맞춰 짧은 쪽을 늘림 → 여백 없이 꽉 차게
            cw = ch * mw / mh
        else:
            ch = cw * mh / mw
        if cw < mw:  # 모델 입력보다 작게는 안 자름 (확대해도 정보가 늘지 않음)
            cw, ch = mw, mh
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        cw, ch = min(cw, w), min(ch, h)
        x0 = min(max(0.0, cx - cw / 2), w - cw)
        y0 = min(max(0.0, cy - ch / 2), h - ch)
        if cw * ch >= self.CROP_FULL_RATIO * w * h:
            return 0, 0, w, h
        return int(x0), int(y0), int(round(x0 + cw)), int(round(y0 + ch))

    def reset(self):
        self.model.predictor = None
        self.bt = self._new_tracker()  # 트래커 초기화
        self.crop_used = None
        self._crop_base = None
        self.box_state = {}  # 박스 안정화 필터 상태 (트랙별)
        self.an.reset()
        self.k = 0
        self.last_det = None   # 마지막 추론 결과
        self.box_vel = {}      # 트랙별 박스 네 변의 이동량 (추론 1회 간격당)

    def _hook_preprocess(self):
        """모델에 실제로 들어가는 입력 텐서를 붙잡아 둠 (참조만 저장 — 화면을 볼 때만 렌더 스레드가 변환)."""
        pr = self.model.predictor
        if pr is None or getattr(pr, "_keep_input", False):
            return
        orig = pr.preprocess

        def keep(im):
            x = orig(im)
            self.model_in = x
            return x
        pr.preprocess, pr._keep_input = keep, True

    def model_view(self):
        """마지막 추론의 모델 입력 이미지(RGB uint8)와 검출 전부(크롭 좌표). 모델 입력 화면을 볼 때만 호출."""
        x, trk = getattr(self, "model_in", None), self.bt
        if x is None or getattr(trk, "last_in", None) is None or self.crop_used is None:
            return None
        img = (x[0].permute(1, 2, 0).float().cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
        x0, y0, x1, y1 = self.crop_used
        xyxy, conf, cls, tracked = trk.last_in
        return {"img": img, "shape": (y1 - y0, x1 - x0), "crop": self.crop_used, "frame_wh": self.frame_wh, "names": self.names,
                "det": (xyxy - np.float32([x0, y0, x0, y0]), conf, cls, tracked)}

    def detect(self, frame, t):
        h, w = frame.shape[:2]
        self.frame_wh = w, h
        # 적응형 크롭: 구역 근처만 잘라 추론 → 같은 192x320 비용으로 구역 안 해상도가 올라감. 결과는 원본 좌표로 되돌려 추적.
        x0, y0, x1, y1 = self._crop_rect(frame) if self.crop_on else (0, 0, w, h)
        self.crop_used = (x0, y0, x1, y1)
        img, sx, sy = frame[y0:y1, x0:x1], 1.0, 1.0
        if self.infer_filter:  # 모델 입력 크기로 먼저 줄이고(LetterBox 와 같은 방식) 그 위에 필터 → 모델이 보는 이미지에 효과
            img, sx, sy = resize_like_letterbox(img, self.imgsz)
            img = self.infer_filter.apply(img)
        r = self.model.predict(img, classes=self.class_ids, conf=self.conf,
                               agnostic_nms=self.pack.agnostic_nms,  # 같은 차가 car/truck 로 이중 검출되는 것 방지
                               verbose=False)[0]
        self._hook_preprocess()  # 첫 추론 때 predictor 가 생기므로 그 뒤에 걸어 둠
        data = r.boxes.data.clone()
        if len(data):
            if sx != 1.0 or sy != 1.0:  # 줄인 이미지 좌표 → 크롭 좌표
                data[:, [0, 2]] *= sx
                data[:, [1, 3]] *= sy
            data[:, [0, 2]] += x0
            data[:, [1, 3]] += y0
        tracks = self.bt.update(Boxes(data, (h, w)).cpu().numpy(), frame)
        if len(tracks) == 0:  # 이번 추론에 트랙이 하나도 없음 → 예측 프레임도 비워야 함 (안 비우면 사라진 차가 깜빡이며 남음)
            self.last_det, self.box_vel = None, {}
            return empty_detections()
        det = sv.Detections(xyxy=tracks[:, :4].astype(np.float32), confidence=tracks[:, 5].astype(np.float32),
                            class_id=tracks[:, 6].astype(int), tracker_id=tracks[:, 4].astype(int))
        raw = getattr(self.bt, "raw_xyxy", None)
        if self.RAW_BOXES and raw is not None and len(raw) == len(det):
            det.xyxy = raw.copy()
        det.xyxy = np.clip(det.xyxy, [0, 0, 0, 0], [w, h, w, h]).astype(np.float32)
        if self.BOX_SMOOTH:
            det.xyxy = self._stabilize(det, t)
        # 예측 프레임용: 직전 추론 대비 박스 네 변이 얼마나 움직였는지
        prev = {} if self.last_det is None else dict(zip(self.last_det.tracker_id.tolist(), self.last_det.xyxy))
        self.box_vel = {tid: (b - prev[tid]) if tid in prev else np.zeros(4, np.float32)
                        for tid, b in zip(det.tracker_id.tolist(), det.xyxy)}
        self.last_det, self.frame_wh = det, (w, h)
        return det

    def predict(self, frac):
        """마지막 추론 이후 frac(=추론 간격 중 몇 번째인지 / 간격) 만큼 박스를 밀어 예측."""
        if self.RAW_BOXES:
            d = self.last_det
            if d is None or not len(d):
                return empty_detections()
            # 실제 검출 박스의 네 변을 직전 이동량만큼 밀어 냄 (크기 변화도 실제 관측대로)
            vel = np.array([self.box_vel.get(t, np.zeros(4)) for t in d.tracker_id.tolist()], np.float32)
            w, h = self.frame_wh
            xyxy = np.clip(d.xyxy + vel * frac, [0, 0, 0, 0], [w, h, w, h]).astype(np.float32)
            return sv.Detections(xyxy=xyxy, class_id=d.class_id.copy(), confidence=d.confidence.copy(),
                                 tracker_id=d.tracker_id.copy())
        trk = self.bt
        if trk is None:
            return empty_detections()
        rows = [s for s in trk.tracked_stracks if s.is_activated and s.state == TrackState.Tracked]
        if not rows:
            return empty_detections()
        m = np.array([s.mean[:4] + s.mean[4:8] * frac for s in rows])  # (cx, cy, aspect, h)
        w, h = m[:, 2] * m[:, 3], m[:, 3]
        xyxy = np.stack([m[:, 0] - w / 2, m[:, 1] - h / 2, m[:, 0] + w / 2, m[:, 1] + h / 2], 1)
        return sv.Detections(xyxy=xyxy.astype(np.float32),
                             class_id=np.array([int(s.cls) for s in rows]),
                             confidence=np.array([s.score for s in rows], np.float32),
                             tracker_id=np.array([s.track_id for s in rows]))

    def step(self, frame, t):
        """프레임 1장 처리. (검출 결과, 표시 정보, 실제 추론 여부, 단계별 ms) — 그리기는 렌더 스레드 몫."""
        j = self.k % self.det_every
        self.k += 1
        t0 = time.perf_counter()
        det = self.detect(frame, t) if j == 0 else self.predict(j / self.det_every)
        t1 = time.perf_counter()
        if j == 0:
            info = self.an.update(det, t, frame.shape, self.crop_used)
            self.an.vote_colors(frame, det)
        else:
            info = self.an.peek(det)
        t2 = time.perf_counter()
        ms = {"infer": (t1 - t0) * 1000, "analyze": (t2 - t1) * 1000, "draw": 0.0}
        return det, info, j == 0, ms
