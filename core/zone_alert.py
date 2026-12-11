"""구역 감시 분석기 (팩 analyzer: zone_alert) — 교통 카운트 선 대신 '구역 안에 무엇이 얼마나 오래 있나'로 판단.

  - 진입(enter): 대상 물체가 감지 구역 안에 ENTER_HOLD 초 넘게 머물면 트랙당 한 번 셈
  - 경보(alert): pack.yaml 의 alerts 규칙마다
        classes   : 어떤 클래스 (비우면 전부)
        min_count : 구역 안에 동시에 몇 개 이상이면
        hold_s    : 그 상태가 몇 초 넘게 이어지면 경보 시작
        clear_s   : 조건이 풀린 뒤 몇 초 지나면 경보 해제 (깜빡임 방지)
    경보가 시작될 때 이벤트(dir=alert, cls=규칙 이름)를 저장소에 남기고, 끝나면 지속 시간을 채워 갱신.

보정·구역 기하(화면 ↔ 도로 m, 다각형 구역)는 교통 분석기(core.analyzer.Analyzer)의 것을 그대로 물려받음.
"""
from collections import deque
import time
import supervision as sv
from core.analyzer import Analyzer


class ZoneAlertAnalyzer(Analyzer):
    ENTER_HOLD = 0.5   # 초 — 구역 안에 이만큼 머물러야 진입으로 셈 (한 번 스친 오검출을 거름)
    LOST_S = 0.6       # 초 — 경보 조건을 셀 때 이 시간 안에 검출된 트랙만 (추론 1~2번 놓쳐도 유지)
    PURGE_S = 3.0      # 초 — 이만큼 안 보이면 트랙 정보를 지움

    def __init__(self, cfg, names=None, pack=None):
        rules = (pack.alerts if pack else None) or []
        self.rules = [{"name": str(r.get("name", f"경보{i + 1}")), "classes": set(r.get("classes") or []),
                       "min_count": max(1, int(r.get("min_count", 1))), "hold_s": float(r.get("hold_s", 2.0)),
                       "clear_s": float(r.get("clear_s", 3.0))} for i, r in enumerate(rules)]
        super().__init__(cfg, names=names, pack=pack)

    def reset(self):
        super().reset()
        self.counts = {}
        self.alerts = {r["name"]: {"since": None, "active": False, "off_since": None, "ev": None, "ids": set()} for r in self.rules}

    def geometry(self):
        g = super().geometry()
        return {**g, "line": [], "speed": []}  # 카운트 선·속도 선은 이 분석기에서 안 씀 → 그리지 않음

    # ---- 추론 프레임 ----
    def update(self, det, t, frame_shape=None, rect=None):
        if self.t_first is None:
            self.t_first = t
        info = []
        if len(det):
            anchors = det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)  # 바닥에 닿는 점으로 구역 안/밖 판단
            road = self.to_road(anchors)
            confs = det.confidence if det.confidence is not None else [1.0] * len(det)
            for (x, y), a, tid, cls, cf in zip(road, anchors, det.tracker_id, det.class_id, confs):
                tr = self._track(int(tid), t)
                name = self.names.get(int(cls), str(int(cls)))
                tr["votes"][name] = tr["votes"].get(name, 0.0) + float(cf)  # 트랙이 사는 동안 신뢰도 누적 투표
                tr["cls"] = max(tr["votes"], key=tr["votes"].get)
                tr["seen"] = t
                tr["img"].append((int(a[0]), int(a[1])))
                inside = self._zone_state(tr, float(x), float(y))
                if inside:
                    tr["in_since"] = tr["in_since"] if tr["in_since"] is not None else t
                    if not tr["counted"] and t - tr["in_since"] >= self.ENTER_HOLD:
                        tr["counted"] = True
                        self._emit({"t": round(t, 2), "id": int(tid), "dir": "enter", "cls": tr["cls"]})
                else:
                    tr["in_since"] = None
        self._check_alerts(t)
        if len(det):
            info = [self._info_zone(self.tracks.get(int(tid))) for tid in det.tracker_id]
        self._purge(t)
        return info

    def _track(self, tid, t):
        tr = self.tracks.get(tid)
        if tr is None:
            tr = self.tracks[tid] = {"id": tid, "img": deque(maxlen=8), "votes": {}, "cls": None, "seen": t,
                                     "inz": False, "in_since": None, "counted": False, "event": None}
        return tr

    def _emit(self, ev):
        ev = {"color": None, "state": None, "speed": None, "sec_speed": None, **ev}
        self.counts[ev["dir"]] = self.counts.get(ev["dir"], 0) + 1
        self.events.appendleft(ev)
        self.all_events.append(ev)
        if self.sink is not None:
            self.sink("new", ev)
        return ev

    def _check_alerts(self, t):
        for r in self.rules:
            st = self.alerts[r["name"]]
            ids = {tid for tid, tr in self.tracks.items()
                   if tr["inz"] and t - tr["seen"] <= self.LOST_S and (not r["classes"] or tr["cls"] in r["classes"])}
            st["ids"] = ids
            if len(ids) >= r["min_count"]:
                st["off_since"] = None
                if st["since"] is None:
                    st["since"] = t
                if not st["active"] and t - st["since"] >= r["hold_s"]:
                    st["active"] = True
                    st["ev"] = self._emit({"t": round(t, 2), "id": min(ids), "dir": "alert", "cls": r["name"],
                                           "state": "active"})
                    print(time.strftime("[%m-%d %H:%M:%S]"), f"경보 시작: {r['name']} (구역 안 {len(ids)}개)", flush=True)
            else:
                st["since"] = None
                if st["active"]:
                    if st["off_since"] is None:
                        st["off_since"] = t
                    if t - st["off_since"] >= r["clear_s"]:
                        st["active"] = False
                        ev = st["ev"]
                        if ev is not None:
                            ev["state"] = "ended"
                            ev["speed"] = round(st["off_since"] - ev["t"], 1)  # 경보가 이어진 시간(초) — 저장소의 speed 칸을 빌려 씀
                            if self.sink is not None:
                                self.sink("final", ev)
                        print(time.strftime("[%m-%d %H:%M:%S]"), f"경보 해제: {r['name']}", flush=True)

    def alert_status(self, t):
        """화면용: 지금 켜진 경보."""
        return [{"name": n, "since": round(t - st["ev"]["t"], 1) if st["ev"] else 0, "n": len(st["ids"])}
                for n, st in self.alerts.items() if st["active"]]

    def _info_zone(self, tr, extra_pt=None):
        if tr is None:
            return {"inside": False, "speed": None, "dir": None, "trail": [], "cls": None, "state": None, "still": None, "color": None}
        alerting = any(st["active"] and tr["id"] in st["ids"] for st in self.alerts.values())
        return {"inside": tr["inz"], "speed": None, "dir": "alert" if alerting else None,
                "trail": list(tr["img"]) + ([extra_pt] if extra_pt else []), "cls": tr["cls"],
                "state": None, "still": None, "color": None}

    # ---- 예측 프레임 / 기타 ----
    def peek(self, det):
        info = []
        if len(det):
            anchors = det.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
            for a, tid in zip(anchors, det.tracker_id):
                info.append(self._info_zone(self.tracks.get(int(tid)), (int(a[0]), int(a[1]))))
        return info

    def vote_colors(self, frame, det):
        self.color_off = None  # 색 판별은 차량용 — 여기선 안 함

    def _purge(self, t):
        for tid in [k for k, v in self.tracks.items() if t - v["seen"] > self.PURGE_S]:
            del self.tracks[tid]
