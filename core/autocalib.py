"""차선·차량 궤적으로 보정·구역 자동 추정 (수동으로 점 4개·폭·길이·구역을 그리지 않게).

입력
  bg     : 차를 지운 배경 (여러 프레임 중앙값)
  tracks : 차량 궤적 [{"cls": "car", "pts": [(t, x1, y1, x2, y2), ...]}, ...]  — 원본 화면 픽셀

방법 (평평한 도로, 카메라 기울어짐(roll) 0, 주점 = 화면 가운데 가정)
  1. 소실점: 차선 도색 직선(Canny·Hough)과 차량 궤적 직선이 모이는 점 (RANSAC)
  2. 초점거리 f: 정해 놓은 f 마다 도로 좌표를 만들어, 차들이 화면 가까운 쪽과 먼 쪽에서 같은 속도로 보이는 f 를 고름
     (f 가 틀리면 다가올수록 빨라지거나 느려짐). 궤적이 모자라면 화각 60° 로 가정
  3. 축척: 승용차 실제 폭(약 1.82m) ↔ 박스 아래 변의 도로 위 폭
  4. 도로 범위: 궤적이 지나간 가로 범위 + 그 바깥 가장 가까운 차선 도색
  5. 구역: 박스가 충분히 크게(정확히) 잡히는 거리 범위. 카운트선은 가운데, 속도선 A·B 는 앞뒤
결과는 지금 설정 형식(calib.points ①②③④, width_m, length_m, zone, line_m, speed_lines) 그대로.
"""
import math

import cv2
import numpy as np

CAR_WIDTH_M = 1.82       # 승용차 폭 중앙값 (소형 1.6~1.7, 중형 1.8~1.86, SUV 1.9)
MIN_BOX_H_FRAC = 0.075   # 구역 먼 끝: 박스 높이가 화면 높이의 이 비율 이상인 곳까지 (모델 입력 192px 기준 약 14px)
DEFAULT_HFOV = 40.0   # 화각을 못 정했을 때 가정 (도로 CCTV 는 줌을 당겨 30~45° 가 흔함)


# ---------------- 1. 배경·차선 도색 ----------------
def median_background(frames):
    return np.median(np.stack(frames), 0).astype(np.uint8)


def lane_mask(bg):
    """밝고 가는 도색(흰색) + 노란색 도색."""
    h, w = bg.shape[:2]
    g = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    k = max(9, int(w / 60) | 1)  # 도색 폭보다 넓은 가로 창 → 탑햇 = 주변보다 밝은 가는 줄
    th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    m1 = th > max(10, np.percentile(th, 90))
    hls = cv2.cvtColor(bg, cv2.COLOR_BGR2HLS)
    m2 = (hls[..., 0] >= 12) & (hls[..., 0] <= 35) & (hls[..., 2] >= 80) & (hls[..., 1] >= 80)
    m = ((m1 | m2) * 255).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def lane_segments(bg):
    h, w = bg.shape[:2]
    m = lane_mask(bg)
    segs = cv2.HoughLinesP(m, 1, np.pi / 180, threshold=30, minLineLength=max(20, h // 25), maxLineGap=max(5, h // 70))
    out = []
    for x1, y1, x2, y2 in (segs.reshape(-1, 4) if segs is not None else []):
        ang = abs(math.degrees(math.atan2(y2 - y1, x2 - x1))) % 180
        if 12 < ang < 168:  # 거의 가로인 줄(횡단보도·정지선)은 진행 방향 차선이 아님
            out.append((float(x1), float(y1), float(x2), float(y2)))
    return out, m


# ---------------- 2. 소실점 ----------------
def _line(seg):
    x1, y1, x2, y2 = seg
    return np.cross([x1, y1, 1.0], [x2, y2, 1.0])


def _dist_to_line_dir(seg, vp):
    """선분 방향과 (선분 가운데 → 소실점) 방향의 각도 차이 (라디안)."""
    x1, y1, x2, y2 = seg
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2
    a1 = math.atan2(y2 - y1, x2 - x1)
    a2 = math.atan2(vp[1] - my, vp[0] - mx)
    d = abs((a1 - a2 + math.pi / 2) % math.pi - math.pi / 2)
    return d


def track_segments(tracks, min_len_frac=0.08, img_h=720):
    """각 궤적의 바퀴 위치(박스 아래 가운데)에 직선 맞춤 → 선분 (화면에서 충분히 길게 움직인 것만)."""
    out = []
    for tr in tracks:
        p = np.array([((b[1] + b[3]) / 2, b[4]) for b in tr["pts"]], np.float64)
        if len(p) < 6 or np.ptp(p[:, 1]) < min_len_frac * img_h:
            continue
        vx, vy, x0, y0 = cv2.fitLine(p.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        t = (p - [x0, y0]) @ [vx, vy]
        out.append((x0 + vx * t.min(), y0 + vy * t.min(), x0 + vx * t.max(), y0 + vy * t.max()))
    return out


def vanishing_point(segs, weights, iters=1500, tol_deg=2.0, seed=0):
    rng = np.random.default_rng(seed)
    if len(segs) < 2:
        return None, 0.0
    L = [_line(s) for s in segs]
    best, best_score = None, -1
    tol = math.radians(tol_deg)
    n = len(segs)
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        p = np.cross(L[i], L[j])
        if abs(p[2]) < 1e-9:
            continue
        vp = p[:2] / p[2]
        sc = sum(w for s, w in zip(segs, weights) if _dist_to_line_dir(s, vp) < tol)
        if sc > best_score:
            best, best_score = vp, sc
    if best is None:
        return None, 0.0
    # 다듬기: 맞는 선분들로 최소제곱 (가중)
    inl = [(s, w) for s, w in zip(segs, weights) if _dist_to_line_dir(s, best) < tol]
    A, b = [], []
    for s, w in inl:
        l = _line(s)
        l = l / math.hypot(l[0], l[1])
        A.append(l[:2] * math.sqrt(w)); b.append(-l[2] * math.sqrt(w))
    vp = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0] if len(A) >= 2 else best
    return vp, best_score / max(1e-9, sum(weights))


def vertical_vp(bg, road_vp, iters=800, seed=0):
    """세로 구조물(기둥·표지판·건물 모서리)이 모이는 점 (보통 화면 아래 멀리). 도로 방향 소실점과 직교 → 초점거리를 구할 수 있음."""
    h, w = bg.shape[:2]
    g = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)
    e = cv2.Canny(cv2.GaussianBlur(g, (3, 3), 0), 60, 150)
    segs = cv2.HoughLinesP(e, 1, np.pi / 720, threshold=30, minLineLength=max(25, h // 20), maxLineGap=3)
    V = []
    for x1, y1, x2, y2 in (segs.reshape(-1, 4) if segs is not None else []):
        ang = abs(math.degrees(math.atan2(y2 - y1, x2 - x1))) % 180
        if 70 < ang < 110:
            s4 = (float(x1), float(y1), float(x2), float(y2))
            if _dist_to_line_dir(s4, road_vp) > math.radians(4):  # 도로 방향 선(차선)은 제외
                V.append(s4)
    if len(V) < 8:
        return None, len(V)
    # 각 선: x = x0 + k (y - y0).  지나는 점 (X, Y):  X - k Y = x0 - k y0  (선형)
    rows = np.array([[1.0, -(s[2] - s[0]) / (s[3] - s[1]), s[0] - (s[2] - s[0]) / (s[3] - s[1]) * s[1],
                      math.hypot(s[2] - s[0], s[3] - s[1])] for s in V])
    rng = np.random.default_rng(seed)
    best, best_sc = None, -1
    for _ in range(iters):
        i, j = rng.choice(len(rows), 2, replace=False)
        A = rows[[i, j], :2]
        if abs(np.linalg.det(A)) < 1e-6:
            continue
        X, Y = np.linalg.solve(A, rows[[i, j], 2])
        if abs(Y - h / 2) < h:  # 화면 근처면 수직 소실점이 아님 (기울어진 다른 선들)
            continue
        res = np.abs(rows[:, 0] * X + rows[:, 1] * Y - rows[:, 2])  # 픽셀 단위 어긋남 (대략)
        inl = res < 3.0
        sc = rows[inl, 3].sum()
        if sc > best_sc:
            best, best_sc, best_inl = (X, Y), sc, inl
    if best is None or best_inl.sum() < 6:
        return None, len(V)
    A, b, wt = rows[best_inl, :2], rows[best_inl, 2], np.sqrt(rows[best_inl, 3])
    X, Y = np.linalg.lstsq(A * wt[:, None], b * wt, rcond=None)[0]
    return (float(X), float(Y)), int(best_inl.sum())


# ---------------- 3. 카메라 기하 ----------------
class Ground:
    """소실점(도로 방향) + 초점거리 f + roll 0 → 도로 좌표 (가로 a, 진행 방향 b), 카메라 높이 1 단위."""
    def __init__(self, vp, f, cx, cy):
        self.f, self.cx, self.cy = f, cx, cy
        self.K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
        self.Ki = np.linalg.inv(self.K)
        n = np.array([0.0, f, cy - vp[1]]); self.n = n / np.linalg.norm(n)          # 바닥 법선 (카메라 좌표, 아래쪽)
        d = self.Ki @ [vp[0], vp[1], 1.0]; d = d - self.n * (d @ self.n); self.d = d / np.linalg.norm(d)  # 진행 방향
        self.e = np.cross(self.d, self.n)                                              # 가로 방향
        if self.e[0] < 0:
            self.e = -self.e

    def to_ground(self, u, v):
        r = self.Ki @ np.vstack([np.atleast_1d(u), np.atleast_1d(v), np.ones(np.size(u))])
        s = self.n @ r
        X = r / np.where(s > 1e-9, s, np.nan)  # 카메라 높이 1
        return self.e @ X, self.d @ X

    def to_image(self, a, b):
        X = np.outer(self.e, np.atleast_1d(a)) + np.outer(self.d, np.atleast_1d(b)) + self.n[:, None]
        p = self.K @ X
        return p[0] / p[2], p[1] / p[2]


CAR_HEIGHT_M = 1.5   # 승용차 높이 중앙값 (세단 1.45, SUV 1.7)
CAR_LENGTH_M = 4.6   # 승용차 길이 중앙값


def _box_ratio_bias(g, tracks, unit):
    """승용차를 도로 방향 상자(폭·높이·길이)로 보고 화면에 투영한 박스 세로/가로 비율 vs 실제 검출 박스 비율.
    f 가 틀리면 카메라가 내려다보는 각도가 틀려서 지붕·옆면이 보이는 정도(세로 길이)가 맞지 않음. 반환: 로그비 중앙값."""
    W, Hh, L = CAR_WIDTH_M / unit, CAR_HEIGHT_M / unit, CAR_LENGTH_M / unit
    out = []
    for tr in tracks:
        if tr.get("cls") not in ("car", None):
            continue
        for (_, x1, y1, x2, y2) in tr["pts"][::2]:
            a, b = g.to_ground((x1 + x2) / 2, y2)
            if not (np.isfinite(a[0]) and b[0] > 0):
                continue
            a, b = a[0], b[0]
            # 바퀴 위치 = 카메라 쪽 끝. 상자: 가로 a±W/2, 진행 b..b+L, 높이 0..H (카메라 높이 1 단위, n 은 아래쪽 → 위로 = -n)
            A = np.array([a - W / 2, a + W / 2] * 4); B = np.array([b, b, b + L, b + L] * 2)
            Z = np.array([0.0] * 4 + [Hh] * 4)
            X = np.outer(g.e, A) + np.outer(g.d, B) + np.outer(g.n, 1 - Z)
            p = g.K @ X
            if np.any(p[2] <= 0):
                continue
            u, v = p[0] / p[2], p[1] / p[2]
            pw, ph = np.ptp(u), np.ptp(v)
            ow, oh = x2 - x1, y2 - y1
            if pw > 0 and ph > 0 and ow > 8 and oh > 8:
                out.append(math.log((oh / ow) / (ph / pw)))
    return (float(np.median(out)) if len(out) >= 20 else None), len(out)


def estimate_f(vp, tracks, w, h, curve=None):
    best = None
    for hfov in np.arange(10, 121, 2.5):
        f = (w / 2) / math.tan(math.radians(hfov) / 2)
        g = Ground(vp, f, vp[0], h / 2)
        unit, _ = car_scale(g, tracks)
        if unit is None:
            return None, None
        bias, n = _box_ratio_bias(g, tracks, unit)
        if bias is None:
            return None, None
        if curve is not None:
            curve.append((float(hfov), round(bias, 3)))
        if best is None or abs(bias) < best[0]:
            best = (abs(bias), f, hfov)
    if best is None or best[2] in (10, 120):  # 범위 끝에 붙으면 못 찾은 것
        return None, None
    return best[1], best[2]


def _boxes(tracks, cars_only=False):
    rows = [b for tr in tracks if not cars_only or tr.get("cls") in ("car", None) for b in tr["pts"]]
    return np.array(rows, np.float64).reshape(-1, 5)


def car_scale(g, tracks):
    """승용차 박스 아래 변의 도로 위 폭(카메라 높이 1 단위) → 1단위 = 몇 m."""
    B = _boxes(tracks, cars_only=True)
    if len(B) < 20:
        return None, len(B)
    a1, _ = g.to_ground(B[:, 1], B[:, 4])
    a2, _ = g.to_ground(B[:, 3], B[:, 4])
    ws = np.abs(a2 - a1)
    ws = ws[np.isfinite(ws)]
    if len(ws) < 20:
        return None, len(ws)
    # 비스듬히 보이면 옆면까지 박스에 들어가 넓어짐 → 아래쪽 30% 분위수
    return CAR_WIDTH_M / float(np.percentile(ws, 30)), len(ws)


# ---------------- 거리 축척: 차선 점선 주기 ----------------
# 점선은 (도색 + 빈 칸) 길이가 도로 종류별로 정해져 있음. 화면에서 점선을 따라가며 반복 주기를 재고 표준 주기와 맞추면
# 앞뒤 방향 축척(= 초점거리)이 정해짐. 표준값은 설정으로 바꿀 수 있음 (도로마다 다를 수 있어 확인 필요로 표시).
DASH_CYCLE_M = {"ex": 20.0, "its": 20.0, "default": 20.0}   # 고속도로: 도색 8m + 빈 칸 12m (확인 필요)


def dash_period(g, mask, lines_a, b0, b1, unit, step=0.05):
    """도로 좌표 가로 위치 lines_a(m) 의 각 선을 따라 b0~b1(m) 를 훑어 점선 반복 주기(m, 이 g 기준) 를 잼.
    점선 조각(1이 이어진 구간)의 시작 위치 간격의 중앙값. 화면에서 1m 가 1.5px 보다 작게 보이는 먼 곳은 조각이 붙어 버려 제외."""
    h, w = mask.shape[:2]
    md = cv2.dilate(mask, np.ones((3, 9), np.uint8))  # 차선 위치가 몇 px 어긋나도 잡히게 가로로 넓힘
    out = []
    bs = np.arange(b0, b1, step)
    for a in lines_a:
        u, v = g.to_image(np.full(len(bs), a / unit), bs / unit)
        ok = np.isfinite(u) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
        dv = np.abs(np.gradient(v)) / step  # px per m
        ok &= dv > 1.5
        if ok.sum() < 200:
            continue
        sig = np.zeros(len(bs), bool)
        sig[ok] = md[v[ok].astype(int), u[ok].astype(int)] > 0
        duty = sig[ok].mean()
        if not (0.15 < duty < 0.75):  # 실선·없음은 점선 아님
            continue
        d = np.diff(np.r_[0, sig.astype(np.int8), 0])
        st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        keep = (en - st) * step >= 0.8  # 0.8m 보다 짧은 조각은 잡음
        st = st[keep]
        if len(st) < 3:
            continue
        gaps = np.diff(bs[st])
        gaps = gaps[(gaps > 4) & (gaps < 60)]
        if len(gaps) >= 2:
            per = float(np.median(gaps))
            spread = float(np.median(np.abs(gaps - per)) / per)
            if spread < 0.2:
                out.append((per, len(gaps), a))
    return out


def f_from_dashes(vp, mask, lane_lines_a, tracks, w, h, b_range, cycle_m, f_grid=None):
    """여러 f 로 점선 주기를 재서 표준 주기(cycle_m)와 맞는 f 를 찾음."""
    best = None
    for hfov in (f_grid if f_grid is not None else np.arange(10, 111, 2.0)):
        f = (w / 2) / math.tan(math.radians(hfov) / 2)
        g = Ground(vp, f, vp[0], h / 2)
        unit, _ = car_scale(g, tracks)
        if unit is None:
            return None
        ps = dash_period(g, mask, lane_lines_a(g, unit), b_range[0](g, unit), b_range[1](g, unit), unit)
        if len(ps) < 1:
            continue
        if len(ps) < 3:  # 여러 차선에서 같은 주기가 나와야 믿음 (비·흐림·화면 글자로 한 줄은 틀리기 쉬움)
            continue
        per = np.array([p[0] for p in ps])
        P = float(np.median(per))
        if np.median(np.abs(per - P)) / P > 0.15:
            continue
        err = abs(math.log(P / cycle_m))
        if best is None or err < best[0]:
            best = (err, f, float(hfov), P, len(ps))
    return best


# ---------------- 4·5. 도로 범위·구역 ----------------
def lane_lines_image(segs, vp, w, h, tol_deg=2.5):
    """소실점으로 모이는 도색 선분을 화면 기준행(h*0.9)에서의 x 로 묶음 → 차선(도로와 평행한 선) 목록 [(x, 선분수, 길이합)]."""
    yr = h * 0.9
    xs = []
    for sg in segs:
        if _dist_to_line_dir(sg, vp) < math.radians(tol_deg):
            mx, my = (sg[0] + sg[2]) / 2, (sg[1] + sg[3]) / 2
            if abs(my - vp[1]) < 1:
                continue
            xs.append((vp[0] + (mx - vp[0]) * (yr - vp[1]) / (my - vp[1]), math.hypot(sg[2] - sg[0], sg[3] - sg[1]),
                       min(sg[1], sg[3]), max(sg[1], sg[3])))
    xs.sort()
    groups = []
    for q in xs:
        if groups and q[0] - groups[-1][-1][0] < max(6, w * 0.012):
            groups[-1].append(q)
        else:
            groups.append([q])
    # 차선은 화면 아래에서 먼 곳까지 길게 이어짐. 짧은 구간에만 있는 줄(횡단보도 줄무늬 옆변, 글자, 그림자)은 버림
    min_extent = 0.3 * (h - vp[1])
    return [(float(np.average([q[0] for q in gr], weights=[q[1] for q in gr])), len(gr), sum(q[1] for q in gr))
            for gr in groups if len(gr) >= 2 and max(q[3] for q in gr) - min(q[2] for q in gr) >= min_extent]


LANE_MIN_M = 2.5    # 차로 폭 최소 (국내 기준 3.0~3.5m, 좁은 길·화면 오차 감안). 이보다 좁은 칸은 화단·갓길·도류대
LANE_MAX_M = 4.5    # 이보다 넓은 칸은 차로 1개가 아님 (안쪽 차선이 안 보였거나 갓길 포함)
MERGE_M = 0.6       # 이보다 가까운 선은 한 줄 (복선 중앙선, 도색 양쪽 가장자리)


def line_color(bg, mask, vp, x_ref, y_ref, h):
    """소실점 ~ (x_ref, y_ref) 직선 위 도색 픽셀의 색 → 'yellow' / 'white' / None."""
    hls = cv2.cvtColor(bg, cv2.COLOR_BGR2HLS)
    ys = np.arange(int(vp[1] + 0.15 * h), int(h * 0.98))
    if len(ys) < 5 or abs(y_ref - vp[1]) < 1:
        return None, 0
    xs = vp[0] + (x_ref - vp[0]) * (ys - vp[1]) / (y_ref - vp[1])
    hue, sat = [], []
    W = mask.shape[1]
    for dx in (-2, -1, 0, 1, 2):
        u = np.round(xs + dx).astype(int)
        ok = (u >= 0) & (u < W)
        yy, uu = ys[ok], u[ok]
        on = mask[yy, uu] > 0
        hue.append(hls[yy[on], uu[on], 0]); sat.append(hls[yy[on], uu[on], 2])
    hue, sat = np.concatenate(hue), np.concatenate(sat)
    if len(hue) < 20:
        return None, len(hue)
    yellow = ((hue >= 12) & (hue <= 35) & (sat >= 70)).mean()
    return ("yellow" if yellow > 0.4 else "white"), len(hue)


def road_layout(bg, mask, lanes, vp, g, unit, A, h):
    """차선(선)과 그 사이 칸을 도로 위 가로 위치(m)로 정리하고, 칸마다 '차로 / 좁음(화단·갓길) / 빈 칸' 을 판정.
    A: 차량 박스 아래 가운데의 가로 위치(m) 들 (차가 실제로 다닌 곳)."""
    yr = h * 0.9
    a_img, _ = g.to_ground(np.array([x for x, _, _ in lanes]), np.full(len(lanes), yr))
    L = []
    for (x, n, ln), a in zip(lanes, a_img):
        if not np.isfinite(a):
            continue
        col, npx = line_color(bg, mask, vp, x, yr, h)
        L.append({"a": float(a) * unit, "x": float(x), "color": col, "len": float(ln)})
    L.sort(key=lambda d: d["a"])
    merged = []
    for d in L:  # 가까운 선 묶기 (복선 노란 중앙선 등)
        if merged and d["a"] - merged[-1]["a"] < MERGE_M:
            m = merged[-1]
            w0, w1 = m["len"], d["len"]
            m["a"] = (m["a"] * w0 + d["a"] * w1) / (w0 + w1)
            m["x"] = (m["x"] * w0 + d["x"] * w1) / (w0 + w1)
            m["len"] = w0 + w1
            if d["color"] == "yellow":
                m["color"] = "yellow"
            m["double"] = True
        else:
            merged.append(dict(d))
    # 차가 그 위를 계속 밟고 다니는 선은 차선 경계가 아님 (비 자국·그림자·가드레일 오검출).
    # 진짜 차선 위치에서는 차 가운데 위치 분포가 골짜기가 됨 → 분포 최대치의 35% 넘게 차가 지나는 선은 버림
    if len(A) >= 30 and merged:
        bins = np.arange(np.percentile(A, 0.5) - 3, np.percentile(A, 99.5) + 3, 0.1)
        hist, _ = np.histogram(A, bins)
        k = np.exp(-0.5 * (np.arange(-15, 16) * 0.1 / 0.3) ** 2)
        dens = np.convolve(hist, k / k.sum(), "same")
        peak = dens.max()
        def dens_at(a):
            i = int((a - bins[0]) / 0.1)
            return dens[i] if 0 <= i < len(dens) else 0.0
        for d in merged:
            d["crossed"] = float(dens_at(d["a"]) / peak) if peak > 0 else 0.0
        merged = [d for d in merged if d["crossed"] <= 0.35]
    # 차가 못 지나갈 만큼 좁은 칸인데 차가 다녔다 → 두 선 중 하나는 가짜. 근거(선분 길이 합)가 약한 쪽을 버림
    nA = max(1, len(A))
    while True:
        bad = [i for i in range(len(merged) - 1)
               if merged[i + 1]["a"] - merged[i]["a"] < LANE_MIN_M
               and ((A > merged[i]["a"]) & (A < merged[i + 1]["a"])).sum() / nA >= 0.015]
        if not bad:
            break
        i = bad[0]
        merged.pop(i if merged[i]["len"] < merged[i + 1]["len"] else i + 1)
    gaps = []
    for l0, l1 in zip(merged, merged[1:]):
        wdt = l1["a"] - l0["a"]
        occ = float(((A > l0["a"]) & (A < l1["a"])).sum()) / nA
        if wdt < LANE_MIN_M:
            kind = "narrow"      # 차가 못 지나갈 폭 → 화단·갓길·도류대·선 오검출
        elif occ >= 0.02:
            kind = "lane"
        else:
            kind = "empty"
        gaps.append({"a0": l0["a"], "a1": l1["a"], "width": wdt, "occ": occ, "kind": kind})
    return merged, gaps


def _clip_poly(P, w, h):
    """다각형을 화면 [0,w]x[0,h] 안으로 자름 (Sutherland–Hodgman)."""
    def clip(P, inside, cross):
        out = []
        for i, cur in enumerate(P):
            prv = P[i - 1]
            if inside(cur):
                if not inside(prv):
                    out.append(cross(prv, cur))
                out.append(cur)
            elif inside(prv):
                out.append(cross(prv, cur))
        return out
    def X(xc):
        return lambda a, b: (xc, a[1] + (b[1] - a[1]) * (xc - a[0]) / (b[0] - a[0]))
    def Y(yc):
        return lambda a, b: (a[0] + (b[0] - a[0]) * (yc - a[1]) / (b[1] - a[1]), yc)
    for inside, cross in ((lambda p: p[0] >= 0, X(0)), (lambda p: p[0] <= w, X(w)),
                          (lambda p: p[1] >= 0, Y(0)), (lambda p: p[1] <= h, Y(h))):
        P = clip(P, inside, cross)
        if not P:
            return []
    return P


def propose(bg, tracks, prior_hfov=None, road_type="default", known_hfov=None):
    """known_hfov: 사용자가 아는 카메라 가로 화각(°) — 있으면 그걸로 거리 축척을 정함 (가장 믿을 만함).
    prior_hfov: 화각을 영상에서 못 구했을 때 쓸 가정값."""
    h, w = bg.shape[:2]
    segs, mask = lane_segments(bg)
    tsegs = track_segments(tracks, img_h=h)
    weights = [math.hypot(s[2] - s[0], s[3] - s[1]) for s in segs] + [3 * math.hypot(s[2] - s[0], s[3] - s[1]) for s in tsegs]
    vp, support = vanishing_point(segs + tsegs, weights)
    info = {"lane_segments": len(segs), "track_lines": len(tsegs), "tracks": len(tracks), "warnings": []}
    if vp is None:
        return None, info | {"error": "소실점을 찾지 못했어요 (차선·차량 궤적 부족)"}
    info["vp"] = [round(float(vp[0]), 1), round(float(vp[1]), 1)]
    info["vp_support"] = round(support, 2)
    lanes = lane_lines_image(segs, vp, w, h)
    yr = h * 0.9

    def lane_a(g, unit):  # 차선들의 도로 위 가로 위치(m)
        a, _ = g.to_ground(np.array([x for x, _, _ in lanes]), np.full(len(lanes), yr))
        return [float(x) * unit for x in a if np.isfinite(x)]

    # ---- 초점거리(= 앞뒤 거리 축척) ----
    f = hfov = None
    if known_hfov:
        hfov = float(known_hfov)
        f = (w / 2) / math.tan(math.radians(hfov) / 2)
        info["f_source"] = f"입력한 화각 {hfov:g}°"
    vv, nv = vertical_vp(bg, vp) if f is None else (None, 0)
    info["vertical_lines"] = nv
    if vv is not None:
        info["vertical_vp"] = [round(vv[0], 1), round(vv[1], 1)]
        f2 = -(vp[1] - h / 2) * (vv[1] - h / 2)  # 직교 소실점: f² = -(v1 - c)·(v2 - c) (주점 x = 소실점 x 가정이라 세로 성분만)
        if f2 > 0:
            hf = math.degrees(2 * math.atan(w / 2 / math.sqrt(f2)))
            if 12 <= hf <= 110:
                f, hfov, info["f_source"] = math.sqrt(f2), hf, "세로 구조물(수직 소실점)"
    if f is None and lanes:
        cyc = DASH_CYCLE_M.get(road_type, DASH_CYCLE_M["default"])
        def b_lo(g, unit):
            return float(g.to_ground(np.array([vp[0]]), np.array([h * 0.97]))[1][0]) * unit
        def b_hi(g, unit):
            return min(b_lo(g, unit) + 120.0, float(g.to_ground(np.array([vp[0]]), np.array([vp[1] + 0.12 * h]))[1][0]) * unit)
        best = f_from_dashes(vp, mask, lane_a, tracks, w, h, (b_lo, b_hi), cyc)
        if best and best[0] < math.log(1.3):
            f, hfov = best[1], best[2]
            info["f_source"] = f"차선 점선 주기 ({cyc:.0f}m 가정, 점선 {best[4]}줄)"
            info["dash_period_m"] = round(best[3], 1)
    if f is None:
        hfov = prior_hfov or DEFAULT_HFOV
        f = (w / 2) / math.tan(math.radians(hfov) / 2)
        info["f_source"] = f"가정 (화각 {hfov:.0f}°)"
        info["warnings"].append(f"세로 구조물·차선 점선으로 화각을 못 정해서 {hfov:.0f}°로 가정했어요 — 카메라 화각을 알면 입력해 주세요 (거리·속도가 화각에 따라 달라져요)")
    info["hfov"] = round(float(hfov), 1)
    g = Ground(vp, f, vp[0], h / 2)

    unit, nw = car_scale(g, tracks)
    if unit is None:
        return None, info | {"error": "승용차가 더 지나간 뒤 다시 시도해 주세요"}
    info["cam_height_m"] = round(unit, 2)
    info["car_widths"] = nw

    # ---- 차가 다닌 범위 ----
    BX = _boxes(tracks)
    A, B = g.to_ground((BX[:, 1] + BX[:, 3]) / 2, BX[:, 4])
    H = (BX[:, 4] - BX[:, 2]) / h
    ok = np.isfinite(A) & (B > 0)
    A, B, H = A[ok] * unit, B[ok] * unit, H[ok]
    # 차로 판정용: 도로를 따라 곧게 달린 궤적만 (옆길에서 들어오거나 꺾는 차는 차선을 가로질러 판정을 흐림)
    par = []
    for tr in tracks:
        P = np.array(tr["pts"], np.float64).reshape(-1, 5)
        a, b = g.to_ground((P[:, 1] + P[:, 3]) / 2, P[:, 4])
        m = np.isfinite(a) & (b > 0)
        a, b = a[m] * unit, b[m] * unit
        if len(a) >= 4 and np.ptp(b) >= 3.0 and abs(np.polyfit(b, a, 1)[0]) < 0.12:
            par.append(a)
    A_par = np.concatenate(par) if sum(len(x) for x in par) >= 40 else A
    info["parallel_tracks"] = len(par)
    p_lo, p_hi = np.percentile(A_par, 2), np.percentile(A_par, 98)
    a_lo, a_hi = p_lo - CAR_WIDTH_M / 2, p_hi + CAR_WIDTH_M / 2
    lines, gaps = road_layout(bg, mask, lanes, vp, g, unit, A_par, h)
    # 차가 다닌 칸(차로) 중 가장 왼쪽·오른쪽 칸의 바깥 선을 도로 가장자리로. 그 사이 빈 칸도 차로 폭이면 포함.
    # 가운데 좁은 칸(중앙 분리 구역)은 양쪽 차로 사이라 포함, 바깥 좁은 칸(화단·갓길)은 제외
    lane_gaps = [k for k, gp in enumerate(gaps) if gp["kind"] == "lane"]
    left = right = None
    if lane_gaps:
        k0, k1 = lane_gaps[0], lane_gaps[-1]
        # 가장자리 선 바깥으로 차가 3% 넘게 다녔으면 그 선은 가장자리가 아님 → 궤적 기준
        if (A_par < gaps[k0]["a0"]).mean() < 0.03:
            left = gaps[k0]["a0"]
        if (A_par > gaps[k1]["a1"]).mean() < 0.03:
            right = gaps[k1]["a1"]
    if left is None:  # 칸 판정이 안 되면 예전 방식: 궤적 바로 바깥 가까운 선
        c = [d["a"] for d in lines if p_lo - 1.5 < d["a"] < p_lo + 0.3]
        left = max(c) if c else None
    if right is None:
        c = [d["a"] for d in lines if p_hi - 0.3 < d["a"] < p_hi + 1.5]
        right = min(c) if c else None
    if left is not None:
        a_lo = left
    if right is not None:
        a_hi = right
    info["edges_from"] = ("차선" if left is not None else "궤적") + "/" + ("차선" if right is not None else "궤적")
    info["lines"] = [{"a_m": round(d["a"], 2), "color": d["color"], **({"double": True} if d.get("double") else {})} for d in lines][:24]
    info["wide_lanes"] = [round(gp["width"], 2) for gp in gaps if gp["kind"] == "lane" and gp["width"] > LANE_MAX_M][:6]
    info["gaps"] = [{"from_m": round(gp["a0"], 2), "width_m": round(gp["width"], 2), "traffic": round(gp["occ"], 3), "kind": gp["kind"]} for gp in gaps][:24]
    inner = [d for d in lines if a_lo + 0.3 < d["a"] < a_hi - 0.3]
    info["n_lanes"] = sum(1 for gp in gaps if gp["kind"] == "lane" and gp["a0"] >= a_lo - 0.1 and gp["a1"] <= a_hi + 0.1) or None
    if info["wide_lanes"]:
        info["warnings"].append(f"차로 폭 {info['wide_lanes']}m 칸이 있어요 — 가운데 차선이 안 보였을 수 있어요")
    if any(d["color"] == "yellow" for d in inner):
        info["center_line"] = "구역 안에 노란 중앙선이 있어요 → 양방향 도로를 함께 세요"
    info["narrow_excluded"] = [round(gp["width"], 2) for gp in gaps if gp["kind"] == "narrow" and (gp["a1"] <= a_lo + 0.1 or gp["a0"] >= a_hi - 0.1)][:6]

    # ---- 거리 범위 ----
    b_near = float(np.percentile(B, 3))
    _, b_bottom = g.to_ground(np.array([vp[0]]), np.array([h * 0.97]))
    if np.isfinite(b_bottom[0]):
        b_near = max(b_near, float(b_bottom[0]) * unit)
    big = B[H >= MIN_BOX_H_FRAC]
    b_far = float(np.percentile(big, 97)) if len(big) > 10 else float(np.percentile(B, 60))
    b_far = min(b_far, b_near + 30.0)
    if b_far - b_near < 4:
        info["warnings"].append("구역이 짧아요 — 차량이 더 지나간 뒤 다시 시도해 보세요")
        b_far = b_near + 4

    W, L = a_hi - a_lo, b_far - b_near
    corners = [(a_lo, b_near), (a_hi, b_near), (a_hi, b_far), (a_lo, b_far)]  # ① 가까운 왼쪽 ② 가까운 오른쪽 ③ 먼 오른쪽 ④ 먼 왼쪽
    u, v = g.to_image(np.array([c[0] for c in corners]) / unit, np.array([c[1] for c in corners]) / unit)
    pts = [[round(float(x), 1), round(float(y), 1)] for x, y in zip(u, v)]
    if pts[0][0] > pts[1][0]:
        pts = [pts[1], pts[0], pts[3], pts[2]]
    # 구역 다각형: 도로 가장자리 선을 따라 (여유 없이) — 화면 밖으로 나간 부분은 화면 가장자리에서 자름
    poly = _clip_poly([tuple(p) for p in pts], w - 1, h - 1)
    zpoly = [[round(float(x), 1), round(float(y), 1)] for x, y in poly] if len(poly) >= 3 else None
    res = {
        "calib": {"points": pts, "width_m": round(W, 2), "length_m": round(L, 2), "mode": "manual"},
        "zone": {"near_m": 0, "far_m": round(L, 1), "margin_m": 0.5, "poly": zpoly},
        "line_m": round(L * 0.5, 1), "speed_lines": [round(L * 0.2, 1), round(L * 0.8, 1)],
    }
    info.update(width_m=round(W, 2), length_m=round(L, 2), near_dist_m=round(b_near, 1))
    info["_g"] = (g, unit)
    return res, info


def draw_result(bg, res, info, segs=None):
    img = bg.copy()
    for s in segs or []:
        cv2.line(img, (int(s[0]), int(s[1])), (int(s[2]), int(s[3])), (0, 255, 255), 2)
    if res:
        p = np.int32(res["calib"]["points"])
        cv2.polylines(img, [p.reshape(-1, 1, 2)], True, (255, 80, 255), 3)
        for i, q in enumerate(p):
            cv2.circle(img, tuple(q), 9, (255, 80, 255), -1)
            cv2.putText(img, str(i + 1), (q[0] - 5, q[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    if info.get("vp"):
        vx, vy = map(int, info["vp"])
        if -2000 < vx < 4000 and -2000 < vy < 4000:
            cv2.drawMarker(img, (vx, vy), (0, 0, 255), cv2.MARKER_CROSS, 30, 3)
    txt = f"W {info.get('width_m')}m L {info.get('length_m')}m hfov {info.get('hfov')} cam_h {info.get('cam_height_m')}m"
    cv2.putText(img, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return img
