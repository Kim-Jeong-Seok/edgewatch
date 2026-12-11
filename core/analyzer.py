"""카운트 규칙: 보정·구역·카운트 선 기하, 차량별 궤적, 속도·방향·통과 판정, 차종 투표, 상태(주행·정차·주차)."""
from collections import deque
import math
import time
import cv2
import numpy as np
import supervision as sv
from core.vehicle_color import car_color, scene_white_balance
from core.vehicles import VEHICLES
from engine.filters import OneEuro


class Analyzer:
    """보정·구역·카운트 선 기하와 차량별 궤적(속도·방향·통과) 관리."""

    sink = None  # 통과 기록을 받는 함수 sink(kind, ev) — 서버에서는 누적 저장소, 평가 도구에서는 없음

    SPEED_WINDOW = 0.75  # 속도 계산에 쓰는 최근 구간(초) — 0.5~1초 범위 비교에서 구간 속도와 가장 잘 맞음
    MIN_SPAN = 0.4       # 속도를 내기 위한 최소 구간(초)
    # 속도 라벨: 2초 시간 가중 이동평균. sample 60~140초 비교에서 1€(여러 설정)·가감속 적응 창보다 떨림·지연 모두 작았음
    # (라벨 연속 변화 0.38 vs 1€ 0.65~2.28, 적응 창 0.47 km/h). 순간 속도가 0.14초마다 ±5km/h 흔들려 1€ 가 정속도 가속으로 착각함.
    SPEED_FIT = "ma"     # ma = 시간 가중 이동평균(기본), ma_adapt = 가감속 적응 창, euro = 1€ 필터, ma = 순간 속도의 시간 가중 이동평균(기본), ma_simple = 단순 평균, lsq = 직선 맞춤 + 지수평활, ends = 양 끝점 (비교용)
    SPEED_MAX_GAP = 1.5  # 검출이 이보다 오래 끊겼다 이어지면 그 사이는 순간 속도로 쓰지 않음(초)
    # 도로 위(m) 바퀴 위치 안정화 (알파-베타). 도로 위에서는 차가 거의 등속이라 필터가 뒤처지지 않음. None 이면 끔.
    ROAD_AB = (0.5, 0.2)
    ROAD_GATE_M = 2.0  # 예측과 2m 넘게 어긋나면 새로 시작
    # 물리 가감속 게이트: 예측 위치와의 차이가 (최대 가감속으로 갈 수 있는 거리 + 그 지점 픽셀 떨림만큼의 거리)를 넘으면 이상치로 버림.
    # 픽셀 떨림 허용치는 지점마다 m 로 바꿔서 씀 (멀리는 1픽셀이 수십 cm).
    A_MAX = 6.0        # m/s² — 승용차 급제동·급가속 상한 근처
    V_MAX_KMH = 200.0  # 이보다 빠른 순간 속도는 물리적으로 불가 → 버림
    GATE_PX = 8.0      # 바퀴 위치 픽셀 떨림 허용 (측정: 평균 6~8px)
    GATE_MISS = 2      # 연속 이만큼 버려지면 실제 움직임으로 보고 검출값으로 다시 시작
    # 1€ 필터 (속도 라벨). 단위 km/h. 정속이면 min_cutoff 로 강하게, 가감속(km/h/s)이 커지면 beta 만큼 컷오프를 올림
    EURO_MIN_CUTOFF = 0.25  # Hz
    EURO_BETA = 0.05
    EURO_D_CUTOFF = 0.5     # Hz — 가감속 추정 자체의 평활
    # 경계 히스테리시스 (이중 마진): 카운트선·속도선은 선 ± LINE_HYST 를 확실히 넘어야 넘어간 것으로 봄.
    # 구역은 들어올 땐 안쪽 ZONE_HYST, 나갈 땐 바깥쪽 ZONE_HYST 를 넘어야 상태가 바뀜.
    LINE_HYST = 0.3   # m
    ZONE_HYST = 0.3   # m
    # 순간 속도 이상값 거르기: 최근 값들의 중앙값에서 크게 벗어난 값은 중앙값으로 바꿈 (박스가 한 번 튄 것).
    # 진짜 가감속이면 다음 값도 같은 쪽으로 벗어나므로 2번 연속이면 받아들임.
    VOUT_N = 5
    VOUT_MIN = 4.0      # km/h — 이보다 작게 벗어난 건 그대로 씀
    VOUT_K = 3.0        # 중앙값 절대편차(MAD)의 몇 배부터 이상값
    ADAPT_MIN_WIN = 0.7   # ma_adapt: 가감속 중 가장 짧은 창(초)
    ADAPT_ACC0 = 5.0      # ma_adapt: 이 가감속(km/h/s ≈ 1.4 m/s²)까진 긴 창 유지, 넘으면 비례해서 줄임
    SPEED_WARMUP = 3    # 순간 속도가 이만큼 모여야 속도를 냄
    LABEL_HYST = 1.0    # 화면 라벨은 이만큼(km/h) 이상 바뀌어야 새 값으로 (소수 흔들림에 숫자가 깜빡이지 않게)
    DIR_MIN_M = 0.5      # 이동평균 창 안에서 이만큼(m) 넘게 움직여야 방향을 정함
    SPEED_MA_WINDOW = 2.0  # 이동평균에 넣는 순간 속도의 시간 범위(초) — 추론이 초당 약 7번이면 약 7개 평균
    SPEED_EMA = 0.4      # 이전 속도에 주는 비중 (지수 이동평균)
    SPEED_WINDOW_FAR = 1.0  # 구역 밖(먼 곳) 속도 구간(초)
    SPEED_EMA_FAR = 0.6
    DUP_WINDOW = 1.0     # 이 시간(초) 안에
    DUP_DIST = 1.5       # 이 좌우 거리(m) 안에서 같은 방향 통과가 또 나오면 중복으로 봄

    def __init__(self, cfg, names=None, pack=None):
        self.names = dict(names or VEHICLES)  # 모델 클래스 번호 → 키 (팩이 정함, 기본은 차종 4개)
        self.pack = pack
        self.set_geometry(cfg)
        self.reset()

    def reset(self):
        self.spots = []        # 멈춰 있는 자리 기록 — ID 가 바뀌어도 정차 시작 시각을 이어받음
        self.color_off = None  # 색 판별을 쉬는 이유 ("dark" 야간, "gray" 흑백 화면)
        self.counts = {"approach": 0, "away": 0}
        self.tracks = {}
        self.events = deque(maxlen=50)
        self.n_gated = 0       # 물리 게이트로 버린 검출 수 (확인용)
        self.all_events = []   # 이번 재생(초기화 이후) 전체 통과 기록 — F1 채점용
        self.t_first = None    # 초기화 이후 처음 처리한 영상 시각
        self.crossings = deque(maxlen=20)  # (t, x, dir) 최근 통과 기록 — 중복 카운트 방지용

    def set_geometry(self, cfg):
        c = cfg["calib"]
        self.W, self.L = float(c["width_m"]), float(c["length_m"])
        src = np.float32(c["points"])
        dst = np.float32([[0, 0], [self.W, 0], [self.W, self.L], [0, self.L]])
        self.H = cv2.getPerspectiveTransform(src, dst)        # 이미지 → 도로(m)
        self.Hinv = cv2.getPerspectiveTransform(dst, src)     # 도로(m) → 이미지
        z = cfg["zone"]
        self.near, self.far = float(z["near_m"]), float(z["far_m"])
        self.margin = float(z.get("margin_m", 0.5))
        self.line_m = float(cfg["line_m"])
        self.speed_a, self.speed_b = sorted(float(v) for v in cfg.get("speed_lines", [1.0, 6.0]))
        # 구역: 다각형(화면 좌표 점 3개 이상)이 있으면 그것, 없으면 예전처럼 보정 사각형 기준 near~far × (0-여유 ~ 폭+여유)
        poly = z.get("poly")
        self.poly_img = np.float32(poly) if poly and len(poly) >= 3 else None
        if self.poly_img is not None:
            self.zone_road = self.to_road(self.poly_img).astype(np.float32)
        else:
            m = self.margin
            self.zone_road = np.float32([[-m, self.near], [self.W + m, self.near], [self.W + m, self.far], [-m, self.far]])
        self.zone_cnt = self.zone_road.reshape(-1, 1, 2)
        self.show_grid = bool(cfg.get("show_grid", True))
        vs = cfg.get("vehicle_state", {})
        self.slow_kmh = float(vs.get("slow_kmh", 15.0))
        self.stop_kmh = float(vs.get("stop_kmh", 3.0))
        self.halt_s = float(vs.get("halt_s", 10))
        self.park_s = float(vs.get("park_s", 300))
        self._build_overlay()

    def to_img(self, pts):
        pts = np.float32(pts).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.Hinv).reshape(-1, 2).round().astype(np.int32)

    def to_road(self, pts):
        pts = np.float32(pts).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

    def geometry(self):
        """브라우저 오버레이용 구역·선·격자 (원본 픽셀 좌표)."""
        L = lambda a: np.asarray(a).tolist()
        return {"zone": L(self.zone_poly), "line": L(self.line_pts),
                "speed": [[n, L(p)] for n, p in self.speed_pts], "grid": [[y, L(p)] for y, p in self.grid]}

    def zone_span(self, ym):
        """도로 위 가로선 y=ym 이 구역과 겹치는 가로 범위 (a0, a1). 예전 사각형 구역이면 (-여유, 폭+여유). 안 겹치면 None."""
        if self.poly_img is None:
            return -self.margin, self.W + self.margin
        P = self.zone_road
        xs = []
        for (x0, y0), (x1, y1) in zip(P, np.roll(P, -1, 0)):
            if y0 != y1 and (y0 - ym) * (y1 - ym) <= 0:
                xs.append(float(x0 + (ym - y0) / (y1 - y0) * (x1 - x0)))
        return (min(xs), max(xs)) if xs else None

    def _span_line(self, ym):
        """그릴 선: 다각형이면 구역 안 부분만, 예전 사각형이면 0~폭."""
        if self.poly_img is None:
            return self.to_img([[0, ym], [self.W, ym]])
        sp = self.zone_span(ym)
        return self.to_img([[sp[0], ym], [sp[1], ym]]) if sp else self.to_img([[0, ym], [self.W, ym]])

    def _build_overlay(self):
        self.geom_ver = getattr(self, "geom_ver", 0) + 1
        W, n, f = self.W, self.near, self.far
        self.zone_poly = np.int32(np.round(self.poly_img)) if self.poly_img is not None else self.to_img([[0, n], [W, n], [W, f], [0, f]])
        self.line_pts = self._span_line(self.line_m)
        self.speed_pts = [(nm, self._span_line(ym)) for nm, ym in (("A", self.speed_a), ("B", self.speed_b))]
        # 구간 선(카운트·속도)이 지나는 가로 범위 — 통과 판정에 씀 (선 바깥 옆 차선 차는 안 셈)
        self.spans = {k: self.zone_span(ym) for k, ym in (("L", self.line_m), ("A", self.speed_a), ("B", self.speed_b))}
        self.grid = []
        if self.show_grid:
            b0, b1 = (float(self.zone_road[:, 1].min()), float(self.zone_road[:, 1].max())) if self.poly_img is not None else (n, f)
            for y in range(math.ceil(b0), math.floor(b1) + 1):
                if self.poly_img is None or self.zone_span(y):
                    self.grid.append((y, self._span_line(y)))

    def zone_dist(self, x, y):
        """구역 경계까지의 거리(m). 안쪽 +, 바깥 −."""
        return cv2.pointPolygonTest(self.zone_cnt, (float(x), float(y)), True)

    def in_zone(self, x, y):
        return self.zone_dist(x, y) >= 0

    def _in_span(self, key, x, slack=0.0):
        sp = self.spans.get(key)
        return sp is not None and sp[0] - slack <= x <= sp[1] + slack

    def update(self, det, t, frame_shape=None, rect=None):
        """실제 검출 프레임: 궤적·속도·방향·통과를 갱신하고 차량별 표시 정보를 돌려준다."""
        if self.t_first is None:
            self.t_first = t
        info = []
        if len(det):
            anchors = det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)  # 바퀴가 닿는 지점
            road = self.to_road(anchors)
            # 박스가 화면 아래·좌·우 경계에 닿으면 차체가 잘린 것 → 바닥 중심이 실제와 달라 속도 계산에서 제외
            if frame_shape is not None:
                fh, fw = frame_shape[:2]
                rx0, ry0, rx1, ry1 = rect or (0, 0, fw, fh)  # 추론한 영역(크롭) 경계에 닿아도 잘린 것
                b = det.xyxy
                clipped = (b[:, 3] >= ry1 - 3) | (b[:, 0] <= rx0 + 3) | (b[:, 2] >= rx1 - 3)
            else:
                clipped = np.zeros(len(det), bool)
            # 그 지점에서 GATE_PX 픽셀이 도로 위 몇 m 인지 (세로 방향 = 거리 방향이 가장 민감)
            road2 = self.to_road(anchors + np.array([0.0, self.GATE_PX], np.float32))
            tols = np.hypot(*(road2 - road).T)
            confs = det.confidence if det.confidence is not None else np.ones(len(det), np.float32)
            for (x, y), a, tid, cls, cf, clip, tol in zip(road, anchors, det.tracker_id, det.class_id, confs, clipped, tols):
                tr0 = self.tracks.get(int(tid))
                if tr0 is not None:
                    self._vote_cls(tr0, int(cls), float(cf), bool(clip))
                info.append(self._update_one(int(tid), int(cls), float(x), float(y), a, t, bool(clip), float(tol)))
                if tr0 is None and int(tid) in self.tracks:  # 새 트랙: 첫 검출도 투표에 넣음
                    self._vote_cls(self.tracks[int(tid)], int(cls), float(cf), bool(clip))
                    info[-1]["cls"] = self.tracks[int(tid)]["cls"]
        self._purge(t)
        return info

    # 차종 투표: 한 프레임 결과를 그대로 쓰면 SUV·승합이 car↔truck 으로 깜빡임 (sample.mp4: 트랙 32개 중 18개).
    # 트랙이 사는 동안 검출마다 신뢰도를 차종별로 누적하고, 트럭·버스는 근거가 승용보다 확실히 많을 때만 인정.
    CLS_NONCAR_W = 0.55    # 트럭·버스 표 가중치 (승용의 약 1.8배 근거가 있어야 이김)
    CLS_CLIP_W = 0.5       # 화면 경계에 잘린 박스의 표 가중치 (일부만 보여서 덜 믿음)
    CLS_SWITCH = 1.15      # 이미 정한 차종을 바꾸려면 새 차종 점수가 이만큼 앞서야 함 (깜빡임 방지)

    def _vote_cls(self, tr, cls, conf, clipped=False):
        name = self.names.get(cls, str(cls))
        w = conf * (self.CLS_CLIP_W if clipped else 1.0) * (self.CLS_NONCAR_W if name in ("truck", "bus") else 1.0)
        cw = tr.setdefault("cls_w", {})
        cw[name] = cw.get(name, 0.0) + w
        best = max(cw, key=cw.get)
        cur = tr.get("cls")
        if cur not in cw or best == cur or cw[best] >= cw[cur] * self.CLS_SWITCH:
            tr["cls"] = best
        if tr.get("event") is not None:  # 이미 센 차도 트랙이 끝날 때까지 차종을 다듬음 (통과 기록에 반영)
            tr["event"]["cls"] = tr["cls"]

    def _road_filter(self, tr, x, y, t, tol=None):
        """도로 좌표(m) 바퀴 위치의 박스 떨림을 거름. 위치·속도를 함께 추정하는 알파-베타 필터."""
        if self.ROAD_AB is None:
            return x, y
        al, be = self.ROAD_AB
        st = tr.get("rf")
        if st is None or t - st["t"] > self.SPEED_MAX_GAP:
            tr["rf"] = {"x": x, "y": y, "vx": 0.0, "vy": 0.0, "t": t, "n": 1}
            return x, y
        dt = max(t - st["t"], 1e-3)
        if st["n"] == 1:  # 두 번째 검출: 속도를 처음 두 점으로 시작 (0에서 시작하면 처음 몇 번 속도가 낮게 나옴)
            tr["rf"] = {"x": x, "y": y, "vx": (x - st["x"]) / dt, "vy": (y - st["y"]) / dt, "t": t, "n": 2}
            return x, y
        ex, ey = st["x"] + st["vx"] * dt, st["y"] + st["vy"] * dt   # 예측
        rx, ry = x - ex, y - ey                                     # 예측과 검출 차이
        if math.hypot(rx, ry) > self.ROAD_GATE_M:
            tr["rf"] = {"x": x, "y": y, "vx": 0.0, "vy": 0.0, "t": t, "n": 1}
            return x, y
        # 시작 직후엔 이득을 크게 두고(= 지금까지 모든 점에 직선 맞춤과 같음) 점점 줄여 정상 상태(al, be)로.
        # 처음 두 점으로 잡은 속도가 떨림으로 틀어져 있어도 몇 번 만에 바로잡힘 → 구역 들어오자마자 세는 역방향 차의 속도가 늦게 따라오던 문제 방지
        k = st["n"] + 1
        al, be = max(al, 2 * (2 * k - 1) / (k * (k + 1))), max(be, 6 / (k * (k + 1)))
        rr = math.hypot(rx, ry)
        jump_v = math.hypot(x - st["x"], y - st["y"]) / dt * 3.6
        allow = 0.5 * self.A_MAX * dt * dt + (tol if tol is not None else 0.5)
        if k > 3 and (rr > allow or jump_v > self.V_MAX_KMH):
            miss = st.get("miss", 0) + 1
            if miss < self.GATE_MISS:  # 비현실적인 급점프 → 이번 검출은 버리고 예측 위치를 씀
                tr["rf"] = dict(st, x=ex, y=ey, t=t, miss=miss)
                self.n_gated += 1
                return ex, ey
            tr["rf"] = {"x": x, "y": y, "vx": 0.0, "vy": 0.0, "t": t, "n": 1}  # 계속 어긋남 → 실제 움직임(또는 ID 바뀜)
            return x, y
        nx, ny = ex + al * rx, ey + al * ry
        tr["rf"] = {"x": nx, "y": ny, "vx": st["vx"] + be * rx / dt, "vy": st["vy"] + be * ry / dt, "t": t, "n": k, "miss": 0}
        return nx, ny

    def _line_cross(self, tr, key, ym):
        """선 ym 을 넘었는지 (이중 마진). 선 ± LINE_HYST 바깥의 '확실한 쪽'이 바뀌었을 때만 넘은 것으로 보고,
        그 시각은 기록 중 선을 사이에 둔 마지막 두 검출 사이를 위치 비율로 보간해 구함 (stride·스킵이 있어도 정확).
        반환: (넘은 시각, +1 = 멀어지는 쪽 / -1 = 다가오는 쪽) 또는 None."""
        y = tr["hist"][-1][2]
        h = self.LINE_HYST
        side = 1 if y > ym + h else -1 if y < ym - h else 0
        sides = tr.setdefault("side", {})
        prev = sides.get(key)
        if side == 0:
            return None
        sides[key] = side
        if prev is None or prev == side:
            return None
        H = list(tr["hist"])
        for (t0, _, y0), (t1, _, y1) in zip(reversed(H[:-1]), reversed(H[1:])):
            if y1 != y0 and (y0 - ym) * (y1 - ym) <= 0:
                return t0 + (ym - y0) / (y1 - y0) * (t1 - t0), side
        return H[-1][0], side

    def _zone_state(self, tr, x, y):
        """구역 안/밖 (이중 마진): 들어올 땐 안쪽 ZONE_HYST, 나갈 땐 바깥쪽 ZONE_HYST 를 넘어야 바뀜."""
        d = self.zone_dist(x, y)
        inside = d >= -self.ZONE_HYST if tr.get("inz") else d >= self.ZONE_HYST
        tr["inz"] = inside
        return inside

    def _update_one(self, tid, cls, x, y, a, t, clipped=False, tol=None):
        tr = self.tracks.get(tid)
        if tr is None:
            tr = self.tracks[tid] = {"hist": deque(maxlen=60), "img": deque(maxlen=8), "speed": None,
                                     "dir": None, "counted": False, "cls": self.names.get(cls, str(cls)),
                                     "cross": {}, "sec_speed": None, "event": None}
        prev = tr["hist"][-1] if tr["hist"] else None
        tr["hist"].append((t, x, y))
        tr["img"].append((int(a[0]), int(a[1])))
        tr["seen"] = t
        if not clipped:
            sx, sy = self._road_filter(tr, x, y, t, tol)
            tr.setdefault("vhist", deque(maxlen=60)).append((t, sx, sy))  # 속도 계산용 (잘린 샘플 제외, 안정화한 위치)

        # 구간 속도: 선 A·B 를 지난 시각을 두 프레임 사이 선형 보간으로 구해 (B-A 거리) / (시간 차)
        if prev:
            for name, ym in (("A", self.speed_a), ("B", self.speed_b)):
                c = self._line_cross(tr, name, ym) if self._in_span(name, x) else None  # 선의 구역 안 범위에서만 (예전과 같은 순서)
                if c is not None and name not in tr["cross"]:
                    tr["cross"][name] = c[0]
            if tr["sec_speed"] is None and len(tr["cross"]) == 2:
                dt = abs(tr["cross"]["B"] - tr["cross"]["A"])
                if dt > 0.05:
                    tr["sec_speed"] = (self.speed_b - self.speed_a) / dt * 3.6
                    if tr["event"] is not None:  # 카운트 선을 먼저 지난 경우 이벤트에 나중에 채움
                        tr["event"]["sec_speed"] = round(tr["sec_speed"], 1)

        # 속도·방향: 최근 SPEED_WINDOW 초 동안의 위치들에 직선을 맞춘 기울기(최소제곱).
        # 양 끝 두 점만 쓰면 그 프레임의 박스 떨림이 그대로 스파이크가 되므로, 구간 안 모든 점을 씀.
        # 구역 밖(멀리)은 1픽셀이 수십 cm 라 떨림이 커서 더 긴 구간·강한 평활을 씀
        near = self._zone_state(tr, x, y)
        if self.SPEED_FIT in ("ma", "ma_simple", "euro", "ma_adapt"):
            # 순간 속도 = 직전 실제 검출 → 이번 검출 사이 이동 거리 / 시간 (예측 프레임은 안 씀 — 이 함수는 검출 프레임에서만 불림).
            # 각 순간 속도는 [이전 검출 시각, 이번 검출 시각] 구간 전체를 대표함.
            vh = tr.get("vhist", ())
            if not clipped and len(vh) >= 2 and vh[-1][0] > vh[-2][0]:
                (t0, x0, y0), (t1, x1, y1) = vh[-2], vh[-1]
                if t1 - t0 <= self.SPEED_MAX_GAP:
                    v_inst = self._clean_inst(tr, math.hypot(x1 - x0, y1 - y0) / (t1 - t0) * 3.6)
                    tr.setdefault("vs", deque(maxlen=120)).append((t0, t1, v_inst, y1 - y0))
                    if self.SPEED_FIT == "euro":
                        if "euro" not in tr:
                            tr["euro"] = OneEuro(self.EURO_MIN_CUTOFF, self.EURO_BETA, self.EURO_D_CUTOFF)
                        tr["euro_v"] = tr["euro"](v_inst, t1)
                    if near:  # 통과 기록용: 구역 안에 있던 동안의 순간 속도를 시간 가중으로 누적
                        tr["zsum"] = tr.get("zsum", 0.0) + v_inst * (t1 - t0)
                        tr["zdur"] = tr.get("zdur", 0.0) + (t1 - t0)
            win_s = self.SPEED_MA_WINDOW
            if self.SPEED_FIT == "ma_adapt":
                # 1€ 원리를 이동평균 창에 적용: 가감속이 작으면 긴 창(떨림 꽉), 가감속이 커지면 창을 줄여 바로 따라감.
                # 가감속 = 최근 1초 평균 - 그 전 1초 평균 (순간 속도 자체의 떨림에 덜 민감하도록 1초씩 평균)
                allv = tr.get("vs", ())
                a1 = [s[2] for s in allv if s[1] > t - 1.0]
                a0 = [s[2] for s in allv if t - 2.0 < s[1] <= t - 1.0]
                acc = abs(sum(a1) / len(a1) - sum(a0) / len(a0)) if len(a1) >= 4 and len(a0) >= 4 else 0.0  # km/h/s
                tgt = max(self.ADAPT_MIN_WIN, self.SPEED_MA_WINDOW / (1.0 + max(0.0, acc - self.ADAPT_ACC0) / self.ADAPT_ACC0))
                prev_w = tr.get("win", self.SPEED_MA_WINDOW)
                win_s = tgt if tgt < prev_w else min(tgt, prev_w + 0.15)  # 줄일 땐 바로, 늘릴 땐 천천히
                tr["win"] = win_s
            lo = t - win_s
            vs = [s for s in tr.get("vs", ()) if s[1] > lo]
            # 처음 잡힌 직후 1~2개 값은 차가 화면 끝에서 막 나타나 박스가 커지는 중이라 틀림(5, 10 km/h 처럼 낮게) → 3개 모이면 표시
            if len(tr.get("vs", ())) >= self.SPEED_WARMUP and vs:
                if self.SPEED_FIT == "ma_simple":  # 비교용: 개수로 나누는 단순 평균
                    w = [1.0] * len(vs)
                else:
                    # 보상: 추론이 빠지거나(검출 누락·박스 잘림) 간격이 길었던 구간도 그 시간만큼 반영되도록 시간 가중.
                    # 창 경계에 걸친 가장 오래된 구간은 창 안에 든 시간만큼만 반영 → 값이 빠질 때 계단처럼 튀지 않음.
                    w = [min(s[1], t) - max(s[0], lo) for s in vs]
                tot = sum(w)
                if self.SPEED_FIT == "euro" and tr.get("euro_v") is not None:
                    tr["speed"] = tr["euro_v"]
                elif tot > 0:
                    tr["speed"] = sum(wi * s[2] for wi, s in zip(w, vs)) / tot
                # 창 안 실제 이동량 (경계에 걸친 구간은 걸친 비율만큼)
                dy = sum(s[3] * (wi / (s[1] - s[0]) if self.SPEED_FIT != "ma_simple" else 1.0) for wi, s in zip(w, vs))
                if abs(dy) > self.DIR_MIN_M:
                    tr["dir"] = "away" if dy > 0 else "approach"
            self._event_speed(tr)
        span = self.SPEED_WINDOW if near else self.SPEED_WINDOW_FAR
        win = [h for h in tr.get("vhist", ()) if t - h[0] <= span]
        if self.SPEED_FIT not in ("ma", "ma_simple", "euro", "ma_adapt") and not clipped and len(win) >= 3 and win[-1][0] - win[0][0] >= self.MIN_SPAN:
            if self.SPEED_FIT == "lsq":
                T, X, Y = (np.array(c, np.float64) for c in zip(*win))
                tc = T - T.mean()
                den = float((tc * tc).sum())
                vx, vy = float((tc * (X - X.mean())).sum()) / den, float((tc * (Y - Y.mean())).sum()) / den
                v, dy = math.hypot(vx, vy) * 3.6, vy * (T[-1] - T[0])
                a = self.SPEED_EMA if near else self.SPEED_EMA_FAR
            else:  # 예전 방식 (비교용): 양 끝점
                old = win[0]
                v, dy = math.hypot(x - old[1], y - old[2]) / (t - old[0]) * 3.6, y - old[2]
                a = 0.6
            tr["speed"] = v if tr["speed"] is None else a * tr["speed"] + (1 - a) * v
            if abs(dy) > self.DIR_MIN_M:
                tr["dir"] = "away" if dy > 0 else "approach"
            ev = tr.get("event")
            if ev is not None and ev["speed"] is None:  # 통과 순간엔 차체가 잘려 못 쟀던 경우 → 처음 잰 값으로 채움
                ev["speed"] = round(tr["speed"], 1)
        self._update_state(tr, x, y, t)

        # 카운트 선 통과 (선의 좌우 범위 안에서만, 트랙당 1번)
        c = self._line_cross(tr, "L", self.line_m) if prev and self._in_span("L", x) else None  # 카운트 선의 구역 안 범위에서만
        if c is not None and not tr["counted"]:
            tc, side = c
            d = "away" if side > 0 else "approach"
            t = tc  # 이벤트 시각 = 선을 지난 정확한 시각 (두 검출 사이 보간)
            tr["counted"] = True
            # 같은 차에 박스가 2개 잡혀 ID 2개가 동시에 통과하는 경우 → 1대로 처리
            dup = any(t - ct <= self.DUP_WINDOW and cd == d and abs(x - cx) <= self.DUP_DIST
                      for ct, cx, cd in self.crossings)
            self.crossings.append((t, x, d))
            if dup:
                return self._info(tr, x, y)
            self.counts[d] += 1
            ev = {
                "t": round(t, 1), "id": tid, "cls": tr["cls"], "dir": d,
                "color": tr.get("color"), "state": tr.get("state"),
                "speed": None if tr["speed"] is None else round(tr["speed"], 1),
                "sec_speed": None if tr["sec_speed"] is None else round(tr["sec_speed"], 1),
                "wall": time.strftime("%H:%M:%S"),
            }
            tr["event"] = ev
            self._event_speed(tr)
            self.events.appendleft(ev)
            self.all_events.append(ev)
            if self.sink is not None:
                self.sink("new", ev)
        return self._info(tr, x, y)

    def _clean_inst(self, tr, v):
        hist = tr.setdefault("vraw", deque(maxlen=self.VOUT_N))
        out = v
        if len(hist) >= 3:
            med = float(np.median(hist))
            mad = float(np.median([abs(h - med) for h in hist]))
            if abs(v - med) > max(self.VOUT_MIN, self.VOUT_K * 1.4826 * mad):
                side = 1 if v > med else -1
                if tr.get("vout") == side:   # 2번 연속 같은 쪽 → 실제 변화로 봄
                    tr["vout"] = None
                else:
                    tr["vout"] = side
                    out = med
            else:
                tr["vout"] = None
        hist.append(v)
        return out

    EV_MIN_ZONE_S = 0.3  # 구역 안 데이터가 이보다 짧으면 통과 속도로 이동평균 값을 임시로 씀

    def _event_speed(self, tr):
        """통과 기록의 속도 = 구역 안에 있던 동안의 평균 속도 (시간 가중). 카운트 선을 지난 뒤에도 차가 구역에 있는 동안 계속
        갱신되고, 구역을 나가면 더 쌓이지 않아 그대로 확정됨. 역방향 차는 구역에 들어오자마자 선을 지나서 통과 순간 값은
        검출 몇 번뿐인 데이터라 부정확했음."""
        ev = tr.get("event")
        if ev is None:
            return
        zd = tr.get("zdur", 0.0)
        if zd >= self.EV_MIN_ZONE_S:
            ev["speed"] = round(tr["zsum"] / zd, 1)
        elif ev["speed"] is None and tr.get("speed") is not None:
            ev["speed"] = round(tr["speed"], 1)

    def _label_speed(self, tr):
        v = tr.get("speed")
        if v is None:
            return None
        shown = tr.get("speed_shown")
        if shown is None or abs(v - shown) >= self.LABEL_HYST:
            tr["speed_shown"] = shown = round(v)
        return shown

    def _info(self, tr, x, y, extra_pt=None):
        trail = list(tr.get("img", [])) + ([extra_pt] if extra_pt else [])
        return {"inside": tr["inz"] if tr and "inz" in tr else self.in_zone(x, y), "speed": self._label_speed(tr) if tr else None, "dir": tr.get("dir"), "trail": trail,
                "cls": tr.get("cls") if tr else None,
                "state": tr.get("state"), "still": tr.get("still_for"), "color": tr.get("color")}

    def _update_state(self, tr, x, y, t):
        """주행 / 서행 / 정차 / 주차. 속도 문턱에 여유(히스테리시스)를 둬서 경계에서 깜빡이지 않게 함."""
        v = tr.get("speed")
        if v is None:
            return
        still = tr.get("still_since")
        if still is None and v < self.stop_kmh:
            still = t
            for sp in self.spots:  # 같은 자리에 서 있던 차(트래킹 ID 만 바뀐 경우)
                if math.hypot(sp["x"] - x, sp["y"] - y) <= 1.0:
                    still = min(still, sp["since"])
            tr["still_since"] = still
        elif still is not None and v > self.stop_kmh * 2:
            tr["still_since"] = still = None
        if still is not None:
            dur = t - still
            # 도로교통법 제2조: 일시정지(제30호) = 바퀴를 잠깐 완전히 멈춤, 정차(제25호) = 5분을 초과하지 않는 정지,
            # 주차(제24호) = 5분 초과. 잠깐 멈춤과 정차는 시간으로만 가름 (halt_s).
            tr["state"] = "parked" if dur > self.park_s else "stopped" if dur > self.halt_s else "halt"
            tr["still_for"] = dur
            sp = next((sp for sp in self.spots if math.hypot(sp["x"] - x, sp["y"] - y) <= 1.0), None)
            if sp is None:
                self.spots.append({"x": x, "y": y, "since": still, "seen": t})
            else:
                sp.update(x=x, y=y, since=min(sp["since"], still), seen=t)
        else:
            prev = tr.get("state")
            lim = self.slow_kmh + (1.0 if prev == "slow" else -1.0 if prev == "moving" else 0.0)
            tr["state"], tr["still_for"] = ("slow" if v < lim else "moving"), None
        ev = tr.get("event")
        if ev is not None and ev.get("state") is None:
            ev["state"] = tr["state"]

    def vote_colors(self, frame, det):
        """추론 프레임마다 트랙별 색 투표 → 가장 많이 나온 색 (가려짐·그림자 한 번에 흔들리지 않게)."""
        gains, self.color_off = scene_white_balance(frame)
        if self.color_off or not len(det):
            return
        fh, fw = frame.shape[:2]
        for tid, b in zip(det.tracker_id.tolist(), det.xyxy):
            tr = self.tracks.get(int(tid))
            if tr is None or b[3] >= fh - 3 or b[0] <= 3 or b[2] >= fw - 3 or b[3] - b[1] < 30:
                continue  # 잘렸거나 너무 작은 박스는 건너뜀
            r = car_color(frame, b, gains)
            if r is None:
                continue
            votes = tr.setdefault("cvotes", {})
            votes[r[0]] = votes.get(r[0], 0.0) + r[1]
            if sum(votes.values()) >= 1.5:
                tr["color"] = max(votes, key=votes.get)
                ev = tr.get("event")
                if ev is not None:
                    ev["color"] = tr["color"]

    def peek(self, det):
        """예측 프레임: 상태는 바꾸지 않고 표시 정보만 만든다."""
        info = []
        if len(det):
            anchors = det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            road = self.to_road(anchors)
            for (x, y), a, tid in zip(road, anchors, det.tracker_id):
                tr = self.tracks.get(int(tid), {})
                info.append(self._info(tr, x, y, (int(a[0]), int(a[1]))))
        return info

    def _purge(self, t):
        for tid in [k for k, v in self.tracks.items() if t - v["seen"] > 3.0]:
            ev = self.tracks[tid].get("event")
            if ev is not None and self.sink is not None:
                self.sink("final", ev)  # 차가 떠남 → 최종 차종·속도로 저장
            del self.tracks[tid]
        self.spots = [sp for sp in self.spots if t - sp["seen"] <= 30.0]
