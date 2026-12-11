"""추론 전처리 필터: 모델에 넣기 직전 이미지(크롭을 모델 입력 크기로 줄인 것)에 대비 보정·선명화 등을 적용.

설정 "infer_filter": 적용 순서대로 이름 목록. 빈 목록이면 아무것도 안 함 (기존과 완전히 같은 결과).
- "clahe"      : 밝기(LAB 의 L) 채널에 지역 대비 평활화 (CLAHE). 어두운 곳·역광에서 윤곽이 살아남
- "clahe_dark" : 이미지가 어두울 때만(흑백 평균 밝기 < DARK_L) clahe — 낮에는 그대로 두고 밤·해질녘에만 적용
- "wb"         : 화이트밸런스. 가로등(주황)·카메라 색 틀어짐을 걷어내 차체 본래 색·경계가 살아나게 (shades-of-gray, p=6)
- "contrast"   : 전역 대비 늘이기. 밝기 하위 1%~상위 99% 를 0~255 로 펼침 (안개·비·해질녘의 뿌연 화면). CLAHE 와 달리
                 지역 잡음·후광을 키우지 않고 색상(비율)은 유지
- "sharpen"    : 3x3 선명화 커널
- "gray"       : 흑백 (모델이 컬러로 학습돼 보통 손해 — 비교용)

모델 입력 크기로 줄인 뒤에 필터를 거는 이유: 모델이 실제로 보는 해상도에서 효과가 나야 하고(원본에서 선명화하면
축소하며 대부분 사라짐), 작은 이미지라 비용도 적음 (192x320 기준 1~3ms).
"""
import cv2
import numpy as np

FILTERS = ("wb", "contrast", "clahe", "clahe_dark", "sharpen", "gray")
DARK_L = 100           # clahe_dark: 흑백 평균 밝기(0~255)가 이보다 낮으면 어두운 장면 (sample.mp4: 낮 150~160, 해질녘 70~80, 밤 10~45)
SHARPEN_KERNEL = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32)

# 화이트밸런스·대비는 프레임마다 값이 튀면 같은 차의 겉모습이 깜빡여 검출 신뢰도·추적이 흔들림 → 지수 평활(EMA)로 천천히 따라감.
# 추론이 초당 약 7번이면 0.15 는 약 1초 시정수 (조명이 바뀌어도 1~2초면 따라잡음).
EMA = 0.15
WB_P = 6                 # shades-of-gray 지수: 1 = gray-world(큰 단색 물체에 끌려감), 클수록 밝은 부분 위주(max-RGB 쪽)
WB_GAIN = (0.6, 1.6)     # 채널 이득 한계 — 밤·흑백·한 가지 색으로 가득 찬 화면에서 엉뚱한 색이 되지 않게
WB_DARK = 25             # 이보다 어두우면(흑백 평균) 화이트밸런스 값 갱신 안 함 (잡음만 키움)
CT_PCT = (1.0, 99.0)     # 대비: 이 백분위를 0·255 로
CT_MAX_GAIN = 2.5        # 대비를 최대 몇 배까지 늘릴지 (밤에 잡음이 폭증하지 않게)
CT_MIN_RANGE = 40        # 백분위 폭이 이보다 좁으면(거의 단색) 이만큼으로 보고 늘림


class InferFilter:
    def __init__(self, names=(), clip_limit=2.0, tile=(8, 8)):
        self.names = [n for n in (names or []) if n in FILTERS]
        self.clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile)
        self.last_dark = None   # 마지막 이미지가 어두웠는지 (clahe_dark 판정, 화면 표시용)
        self.wb_gain = None     # 채널별 이득 (EMA)
        self.ct_lohi = None     # 대비 늘이기 하한·상한 (EMA)
        self._ramp = np.arange(256, dtype=np.float32)
        self._ramp_p = np.arange(256, dtype=np.float64) ** WB_P

    def __bool__(self):
        return bool(self.names)

    def _clahe(self, img):
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = self.clahe.apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    def _wb(self, img):
        hs = [cv2.calcHist([img[::2, ::2]], [c], None, [256], [0, 256]).ravel().astype(np.float64) for c in range(3)]  # 픽셀 대신 히스토그램으로 계산 (빠름)
        n = hs[0].sum()
        if float(hs[0] @ self._ramp + hs[1] @ self._ramp + hs[2] @ self._ramp) / (3 * n) >= WB_DARK or self.wb_gain is None:
            m = np.array([(h @ self._ramp_p / n) ** (1.0 / WB_P) for h in hs], np.float32) + 1e-3  # 채널별 p-노름 평균
            g = np.clip(m.mean() / m, *WB_GAIN)
            self.wb_gain = g if self.wb_gain is None else self.wb_gain + EMA * (g - self.wb_gain)
        lut = np.clip(self._ramp[:, None] * self.wb_gain[None, :], 0, 255).astype(np.uint8)  # (256, 3)
        return cv2.LUT(img, lut.reshape(256, 1, 3))

    def _contrast(self, img):
        y = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hist = np.cumsum(cv2.calcHist([y], [0], None, [256], [0, 256]).ravel())
        hist /= hist[-1]
        lo, hi = (float(np.searchsorted(hist, p / 100.0)) for p in CT_PCT)
        if hi - lo < CT_MIN_RANGE:  # 거의 단색 → 가운데 기준으로 최소 폭
            c = (lo + hi) / 2
            lo, hi = c - CT_MIN_RANGE / 2, c + CT_MIN_RANGE / 2
        cur = np.float32([lo, hi])
        self.ct_lohi = cur if self.ct_lohi is None else self.ct_lohi + EMA * (cur - self.ct_lohi)
        lo, hi = map(float, self.ct_lohi)
        gain = min(255.0 / max(hi - lo, 1.0), CT_MAX_GAIN)
        # 어두운 끝(lo)을 0 에 고정하고 늘림 → 어두운 부분이 더 어두워지지 않음 (밤에 가로등·전조등 때문에 hi 가 높아
        # 가운데 기준으로 늘리면 그림자가 뭉개졌음). 이득이 한계에 걸려도 어두운 쪽 디테일은 밝아지기만 함
        lut = np.clip((self._ramp - lo) * gain, 0, 255).astype(np.uint8)
        return cv2.LUT(img, lut)  # 세 채널에 같은 직선 → 색 비율(색상) 유지

    def apply(self, img):
        out = img
        for n in self.names:
            if n == "wb":
                out = self._wb(out)
            elif n == "contrast":
                out = self._contrast(out)
            elif n == "clahe":
                out = self._clahe(out)
            elif n == "clahe_dark":
                y = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
                self.last_dark = float(y.mean()) < DARK_L
                if self.last_dark:
                    out = self._clahe(out)
            elif n == "sharpen":
                out = cv2.filter2D(out, -1, SHARPEN_KERNEL)
            elif n == "gray":
                out = cv2.cvtColor(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        return out


def resize_like_letterbox(img, hw):
    """ultralytics LetterBox 와 똑같이 축소 (비율 유지, INTER_LINEAR). 이렇게 미리 줄여 두면 LetterBox 는 여백만 붙임.
    돌려주는 값: (축소 이미지, x 배율, y 배율) — 검출 좌표를 원래 크기로 되돌릴 때 씀."""
    h, w = img.shape[:2]
    mh, mw = hw
    r = min(mh / h, mw / w)
    if r >= 1.0:
        return img, 1.0, 1.0
    nw, nh = round(w * r), round(h * r)
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR), w / nw, h / nh
