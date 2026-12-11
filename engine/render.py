"""디버그 화면 그리기 (구역·선·격자, 차량 박스, 모델 입력 화면) 와 렌더 스레드."""
from collections import deque
import queue
import threading
import time
import cv2
import numpy as np
from core.vehicles import VEHICLES


# ---------------- 디버그 화면 그리기 (렌더 스레드) ----------------
# ---------- 레이어 합성 (투명 필름 겹치기) ----------
# 디버그 화면 = [0] 영상  +  [1] 정적 기하 레이어(격자·눈금·구역·속도선·카운트선)  +  [2] 동적 객체(박스·라벨·궤적)  +  [3] HUD(FPS 줄)
# [1] 은 보정·구역·화면 크기가 바뀔 때만 다시 그리고, 매 프레임은 선이 있는 픽셀만 합성함.

GRID_LABEL_EVERY = 2  # 격자 거리 글자 간격 (m)


def draw_static_layer(img, geom, color=True):
    """정적 기하 레이어. color=False 면 1채널 마스크(덮인 정도 0~255)에 흰색으로 같은 도형을 그림."""
    pt = lambda p: (int(p[0]), int(p[1]))
    c = (lambda bgr: bgr) if color else (lambda bgr: 255)
    last = None
    for y, p in geom["grid"]:  # 1m 격자
        cv2.line(img, pt(p[0]), pt(p[1]), c((200, 200, 200)), 1, cv2.LINE_AA)
        # 선은 1m 마다, 글자는 2m 마다. 먼 곳은 그래도 촘촘하니 앞 글자와 16px 안쪽이면 건너뜀
        if y % GRID_LABEL_EVERY == 0 and (last is None or abs(p[1][1] - last) >= 16):
            last = p[1][1]
            org = (int(p[1][0]) + 6, int(p[1][1]) + 5)
            if color:
                cv2.putText(img, f"{y}m", org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 4, cv2.LINE_AA)  # 검은 테두리
            cv2.putText(img, f"{y}m", org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, c((245, 245, 245)), 1, cv2.LINE_AA)
    cv2.polylines(img, [np.int32(geom["zone"]).reshape(-1, 1, 2)], True, c((0, 215, 255)), 2, cv2.LINE_AA)
    for name, (q0, q1) in geom["speed"]:  # 구간 속도 선 A·B (자홍색)
        cv2.line(img, pt(q0), pt(q1), c((255, 80, 255)), 2, cv2.LINE_AA)
        cv2.putText(img, name, (int(q0[0]) - 22, int(q0[1]) + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, c((255, 80, 255)), 2, cv2.LINE_AA)
    if geom["line"]:  # 카운트 선 (구역 감시 팩은 없음)
        cv2.line(img, pt(geom["line"][0]), pt(geom["line"][1]), c((255, 255, 0)), 3, cv2.LINE_AA)


class StaticLayer:
    """정적 레이어 캐시. 검은 바탕에 그린 색 = 색 × 덮인 정도(미리 곱한 알파)라서, 합성은
    결과 = 영상 × (1 - 알파) + 레이어  — 도형이 있는 사각형 영역만 cv2 로 계산.
    격자가 몇 줄 안 되면 매번 직접 그리는 게 더 빠를 수 있어서(sample: 직접 0.6ms vs 합성 0.8ms),
    만들 때 둘 다 재 보고 빠른 쪽을 씀."""
    def __init__(self):
        self.key = None
        self.mode = "draw"
        self.builds = 0

    def _build(self, frame, geom):
        h, w = frame.shape[:2]
        C = np.zeros((h, w, 3), np.uint8)
        A = np.zeros((h, w), np.uint8)
        draw_static_layer(C, geom, True)
        draw_static_layer(A, geom, False)
        ys, xs = np.nonzero(A)
        self.builds += 1
        if not len(ys):
            self.mode = "none"
            return
        self.roi = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)
        y0, y1, x0, x1 = self.roi
        self.C = C[y0:y1, x0:x1].copy()
        self.inv = cv2.merge([255 - A[y0:y1, x0:x1]] * 3)
        test = frame.copy()
        t0 = time.perf_counter()
        for _ in range(3):
            draw_static_layer(test, geom)
        t1 = time.perf_counter()
        for _ in range(3):
            self._blend(test)
        t2 = time.perf_counter()
        self.mode = "blend" if (t2 - t1) < (t1 - t0) else "draw"
        self.cost_ms = {"draw": round((t1 - t0) / 3 * 1000, 2), "blend": round((t2 - t1) / 3 * 1000, 2)}

    def _blend(self, frame):
        y0, y1, x0, x1 = self.roi
        r = frame[y0:y1, x0:x1]
        cv2.add(cv2.multiply(r, self.inv, scale=1 / 255), self.C, dst=r)

    def apply(self, frame, geom):
        key = (frame.shape, repr((geom["grid"], geom["zone"], geom["speed"], geom["line"])))
        if key != self.key:
            self._build(frame, geom)
            self.key = key
        if self.mode == "blend":
            self._blend(frame)
        elif self.mode == "draw":
            draw_static_layer(frame, geom)
        return frame


_static_layers = {}  # 화면 종류별 캐시 (렌더 스레드 하나에서만 씀)


def render_debug(frame, objs, geom, fps_text="", layer="dbg"):
    """넘겨받은 값만으로 그림 — 분석기·트래커 상태를 참조하지 않음 (렌더 스레드에서 안전).
    objs: [{id, b:[x1,y1,x2,y2], dir, sp, in, st, still, col, trail:[(x,y)...]}], geom: Analyzer.geometry() 결과."""
    _static_layers.setdefault(layer, StaticLayer()).apply(frame, geom)  # [1] 정적 기하
    draw_objects_layer(frame, objs)                                      # [2] 동적 객체
    if fps_text:                                                         # [3] HUD
        cv2.putText(frame, fps_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    return frame


def draw_objects_layer(frame, objs):
    """동적 객체 레이어: 박스·라벨·궤적. 차 영역만 칠하므로 영상 위에 바로 그림 (따로 합성하는 것보다 빠름)."""
    for o in objs:
        x1, y1, x2, y2 = map(int, o["b"])
        st = o.get("st")
        if st in ("halt", "stopped", "parked"):
            color = {"halt": (176, 157, 255), "stopped": (90, 90, 255), "parked": (255, 140, 185)}[st]
            tail = f" {({'halt': 'HALT', 'stopped': 'STOP', 'parked': 'PARK'})[st]} {int(o.get('still') or 0)}s"
        else:
            color = {"approach": (80, 220, 80), "away": (0, 140, 255), "alert": (60, 60, 255)}.get(o.get("dir"), (255, 168, 111))  # 방향 판단 중: 연한 파랑
            tail = (f" {'' if o['in'] else '~'}{o['sp']:.0f}km/h" if o.get("sp") is not None else "") + (" SLOW" if st == "slow" else "")
        if not o["in"]:  # 구역 밖: 어둡고 얇은 박스, 속도는 어림값(~)
            color = tuple(int(c * 0.7) for c in color)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2 if o["in"] else 1)
        direction = {"approach": " FWD", "away": " REV", "alert": " ALERT"}.get(o.get("dir"), "")  # 순방향(다가옴) / 역방향(멀어짐)
        label = f"#{o['id']}" + (f" {o['col']}" if o.get("col") else "") + direction + tail
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
        if o["in"] and len(o.get("trail") or ()) >= 2:
            cv2.polylines(frame, [np.int32(o["trail"]).reshape(-1, 1, 2)], False, color, 2, cv2.LINE_AA)


MODEL_VIEW_SCALE = 3  # 모델 입력 화면 확대 배율 (픽셀이 보이게 최근접 확대)


def _text_bg(img, text, org, color, scale=0.45):
    """글자 뒤에 어두운 바탕 상자 (Hershey 글꼴은 굵기마다 글자 폭이 달라 테두리 방식이 어긋남)."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    cv2.rectangle(img, (x - 2, y - th - 3), (x + tw + 2, y + base), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def letterbox_like_model(frame, hw):
    """ultralytics 레터박스와 같은 방식(비율 유지 축소 + 가운데 회색 여백)으로 모델 입력 크기 이미지를 만듦.
    돌려주는 g, (x0, y0): 원본 좌표 → 모델 좌표 = 원본 * g + (x0, y0)."""
    mh, mw = hw
    oh, ow = frame.shape[:2]
    g = min(mh / oh, mw / ow)
    nw, nh = int(round(ow * g)), int(round(oh * g))
    x0, y0 = int(round((mw - nw) / 2 - 0.1)), int(round((mh - nh) / 2 - 0.1))
    canvas = np.full((mh, mw, 3), 114, np.uint8)
    canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, g, (x0, y0)


def render_debug_infer(frame, objs, geom, fps_text, hw, k=3, crop=None):
    """디버그 화면: 모델이 실제로 추론한 영역(크롭)을 모델 해상도로 줄여 k배 (픽셀 그대로) 키운 뒤, 같은 오버레이를 그 좌표로 그림.
    이미지 픽셀은 추론 해상도, 글자·선은 확대한 화면 해상도라 또렷함."""
    cx0, cy0, cx1, cy1 = crop or (0, 0, frame.shape[1], frame.shape[0])
    small, g, (x0, y0) = letterbox_like_model(frame[cy0:cy1, cx0:cx1], hw)
    big = cv2.resize(small, (small.shape[1] * k, small.shape[0] * k), interpolation=cv2.INTER_NEAREST)
    P = lambda p: [((p[0] - cx0) * g + x0) * k, ((p[1] - cy0) * g + y0) * k]
    geo = {"grid": [(y, (P(a), P(b))) for y, (a, b) in geom["grid"]],
           "zone": [P(p) for p in geom["zone"]],
           "speed": [(n, (P(a), P(b))) for n, (a, b) in geom["speed"]],
           "line": [P(p) for p in geom["line"]]}
    obs = []
    for o in objs:
        (bx1, by1), (bx2, by2) = P(o["b"][:2]), P(o["b"][2:])
        obs.append(dict(o, b=[bx1, by1, bx2, by2], trail=[P(q) for q in (o.get("trail") or [])]))
    mh, mw = hw
    tag = f" | crop {cx1 - cx0}x{cy1 - cy0}" if crop and (cx1 - cx0, cy1 - cy0) != (frame.shape[1], frame.shape[0]) else ""
    return render_debug(big, obs, geo, f"{fps_text} | infer {mw}x{mh} x{k}{tag}")


def render_model_input(v, fps_text):
    """모델이 실제로 받은 입력(축소 + 여백) 위에, 그 프레임의 검출을 모델 좌표로 그림.
    색 = 추적된 검출(ID 표시), 회색 = 검출됐지만 추적에 안 쓰인 것(신뢰도 낮음 등)."""
    img = np.ascontiguousarray(v["img"])              # (h, w, 3) RGB 0~255
    mh, mw = img.shape[:2]
    oh, ow = v["shape"]
    g = min(mh / oh, mw / ow)                         # ultralytics 레터박스와 같은 축소 비율·가운데 정렬
    px, py = (mw - ow * g) / 2, (mh - oh * g) / 2
    k = MODEL_VIEW_SCALE
    out = cv2.resize(cv2.cvtColor(img, cv2.COLOR_RGB2BGR), (mw * k, mh * k), interpolation=cv2.INTER_NEAREST)
    xyxy, conf, cls, tracked = v["det"]
    for i in np.argsort(conf):                        # 신뢰도 낮은 것부터 (높은 것이 위에)
        x1, y1, x2, y2 = ((xyxy[i] * g + [px, py, px, py]) * k).astype(int)
        tid = tracked.get(int(i))
        color = (80, 220, 80) if tid is not None else (160, 160, 160)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 1 if tid is None else 2)
        bw, bh = (xyxy[i][2] - xyxy[i][0]) * g, (xyxy[i][3] - xyxy[i][1]) * g
        label = (f"#{tid} " if tid is not None else "") + f"{v.get('names', VEHICLES).get(int(cls[i]), cls[i])} {conf[i]:.2f} {bw:.0f}x{bh:.0f}px"
        _text_bg(out, label, (x1, max(14, y1 - 4)), color)
    cv2.rectangle(out, (int(px * k), int(py * k)), (int((mw - px) * k) - 1, int((mh - py) * k) - 1), (0, 200, 255), 1)  # 영상 영역(바깥은 여백)
    crop = v.get("crop")
    src = f"crop {ow}x{oh} of {v['frame_wh'][0]}x{v['frame_wh'][1]}" if crop and (ow, oh) != tuple(v["frame_wh"]) else f"frame {ow}x{oh}"
    info = f"MODEL INPUT {mw}x{mh} (x{k}) | {src} -> {ow * g:.0f}x{oh * g:.0f} (1/{1 / g:.1f}) | boxes {len(conf)} | {fps_text}"
    _text_bg(out, info, (6, 15), (0, 220, 255))  # 위쪽 (아래는 화면 안내 배지와 겹침)
    return out


def fit_width(im, sw):
    return cv2.resize(im, (sw, round(im.shape[0] * sw / im.shape[1])), interpolation=cv2.INTER_AREA) if 0 < sw < im.shape[1] else im


class Renderer(threading.Thread):
    """디버그 화면(서버가 그린 오버레이)과 카메라 원본 스트림의 그리기·JPEG 인코딩 전용 스레드.
    추론 스레드는 submit() 으로 작업(프레임 + 그릴 값)만 넘기고 기다리지 않음. 밀리면 오래된 작업을 버림."""

    def __init__(self, publish):
        super().__init__(daemon=True, name="renderer")
        self.q = queue.Queue(maxsize=1)
        self.publish = publish
        self.ms = {"draw": deque(maxlen=30), "encode": deque(maxlen=30)}
        self.dropped = 0

    def submit(self, job):
        try:
            self.q.put_nowait(job)
        except queue.Full:
            try:
                self.q.get_nowait()
                self.dropped += 1
            except queue.Empty:
                pass
            self.q.put_nowait(job)

    def avg(self):
        return {k: round(sum(v) / len(v), 1) if v else 0.0 for k, v in self.ms.items()}

    def run(self):
        while True:
            job = self.q.get()
            try:
                frame, sw, q = job["frame"], job["stream_width"], job["jpeg_quality"]
                jpg = jpg_raw = None
                if job["dbg"]:
                    p0 = time.perf_counter()
                    out = render_debug_infer(frame, job["objs"], job["geom"], job["fps_text"], job["infer_hw"], crop=job.get("crop"))
                    p1 = time.perf_counter()
                    ok, buf = cv2.imencode(".jpg", fit_width(out, sw), [cv2.IMWRITE_JPEG_QUALITY, q])
                    jpg = buf.tobytes() if ok else None
                    self.ms["draw"].append((p1 - p0) * 1000); self.ms["encode"].append((time.perf_counter() - p1) * 1000)
                if job["raw"]:  # 카메라 보기 화면: 오버레이 없는 원본을 높은 품질로
                    ok, buf = cv2.imencode(".jpg", fit_width(frame, sw), [cv2.IMWRITE_JPEG_QUALITY, max(90, q)])
                    jpg_raw = buf.tobytes() if ok else None
                jpg_model = None
                if job.get("model_view") is not None:
                    ok, buf = cv2.imencode(".png", render_model_input(job["model_view"], job["fps_text"]))  # 픽셀 그대로 (JPEG 번짐 없음)
                    jpg_model = buf.tobytes() if ok else None
                self.publish(jpg, jpg_raw, jpg_model)
            except Exception as e:  # 그리기 오류가 추론을 멈추지 않게
                print("렌더 오류:", e, flush=True)
