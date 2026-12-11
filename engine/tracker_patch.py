"""ByteTrack 보정: 트래커가 짝지은 원래 검출 박스(raw_xyxy)와 입력 검출 전체(last_in)를 함께 보관.
이 모듈을 import 하면 적용된다."""
from ultralytics.trackers.byte_tracker import BYTETracker
import numpy as np


# ByteTrack 이 돌려주는 박스는 칼만 필터로 다듬은 값이라, 차가 화면 모서리로 들어오며 모양이 빨리 바뀌면
# 실제보다 크게(최대 2배) 나온다. 트래커가 어느 검출과 짝지었는지(idx)를 이용해 원래 검출 박스도 보관한다.
_bt_update = BYTETracker.update


def _bt_update_keep_raw(self, results, img=None, feats=None, **kw):
    out = _bt_update(self, results, img, feats, **kw)
    xyxy = np.asarray(results.xyxy, np.float32).reshape(-1, 4)
    self.raw_xyxy = xyxy[out[:, -1].astype(int)] if len(out) else np.zeros((0, 4), np.float32)
    # 모델 입력 화면용: 트래커에 들어온 검출 전부(추적에 안 쓰인 것 포함)와, 그중 추적된 것의 ID
    self.last_in = (xyxy, np.asarray(results.conf, np.float32).ravel(), np.asarray(results.cls).astype(int).ravel(),
                    {int(i): int(tid) for i, tid in zip(out[:, -1], out[:, 4])} if len(out) else {})
    return out


BYTETracker.update = _bt_update_keep_raw
