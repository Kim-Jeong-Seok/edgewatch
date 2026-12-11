"""차량 색 판정."""
import cv2
import numpy as np


# ---------------- 차량 색상 ----------------
COLOR_KO = {"white": "흰색", "black": "검정", "gray": "회색·은색", "red": "빨강", "orange": "주황",
            "yellow": "노랑", "green": "초록", "blue": "파랑", "purple": "보라"}


def scene_white_balance(frame):
    """화면 전체 색 틀어짐(회색 세계 가정) 보정 이득과, 색 판별을 하면 안 되는 이유.
    이유: "gray" = 보정 후에도 채도가 거의 없음(흑백·IR), "dark" = 너무 어두움(야간 — 전조등·가로등 색에 좌우됨)."""
    small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)
    m = small.reshape(-1, 3).mean(0) + 1e-3
    gains = m.mean() / m
    hsv = cv2.cvtColor(np.clip(small * gains, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV)
    reason = "dark" if hsv[..., 2].mean() < 60 else "gray" if hsv[..., 1].mean() < 12 else None
    return gains.astype(np.float32), reason


def car_color(frame, box, gains):
    """박스 가운데 아래쪽 차체(문·범퍼 높이, 창문·지붕 제외)의 대표 색과 그 비율.
    sample.mp4 정답 차량 109개 프레임으로 기준을 맞춤 (흰색/검정/회색 프레임 단위 정확도 약 68%, 트랙은 여러 프레임 투표)."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    cx1, cx2, cy1, cy2 = int(x1 + 0.15 * w), int(x2 - 0.15 * w), int(y1 + 0.45 * h), int(y1 + 0.9 * h)
    if cx2 - cx1 < 12 or cy2 - cy1 < 8:
        return None
    c = cv2.resize(frame[cy1:cy2, cx1:cx2], (24, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
    hsv = cv2.cvtColor(np.clip(c * gains, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    H, S, V = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    tint = (H >= 110) & (H <= 165) & (V < 150)   # 어두운 보라·남색 = 카메라 색 틀어짐(검정 차가 파랗게 보임) → 무채색 취급
    chrom = (S * V / 255 >= 70) & ~tint          # 채도×밝기 = 실제 색의 진하기
    if chrom.mean() >= 0.3:                       # 유채색 차체
        hh = H[chrom]
        hue = np.select([(hh < 8) | (hh >= 165), hh < 20, hh < 34, hh < 85, hh < 130], ["red", "orange", "yellow", "green", "blue"], "purple")
        names, cnt = np.unique(hue, return_counts=True)
        return str(names[cnt.argmax()]), float(chrom.mean())
    v = float(np.median(V[~chrom]))               # 반사·하이라이트에 덜 흔들리도록 중앙값 밝기
    k = "black" if v < 160 else "white" if v > 220 else "gray"
    return k, float(1 - chrom.mean())
