"""누적 통과 기록 저장소 (SQLite, data/counts.db)."""
from collections import deque
import os
import sqlite3
import threading
import time
from paths import BASE


class CountStore:
    """누적 통과 기록 (SQLite, data/counts.db).
    영상이 처음으로 돌아가도, 설정을 바꿔도, 서버·파이를 다시 켜도 유지 — '카운트 초기화'를 눌러야 0 이 됨.
    기록은 지우지 않고 소스별 초기화 시각만 남김 (나중에 시간대별 통계에 쓸 수 있게). 영상·CCTV 마다 따로 셈."""
    RECENT = 20

    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=10)
        self.db.execute("PRAGMA journal_mode=WAL")      # 쓰는 중 전원이 꺼져도 DB 가 깨지지 않게
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY, source TEXT, wall REAL, run INTEGER, t_video REAL, track INTEGER,
            dir TEXT, cls TEXT, color TEXT, state TEXT, speed REAL, sec_speed REAL)""")
        self.db.execute("CREATE INDEX IF NOT EXISTS events_src ON events(source, wall)")
        self.db.execute("CREATE TABLE IF NOT EXISTS resets (source TEXT PRIMARY KEY, at REAL)")
        self.cache = {}   # source → {"since", "counts", "recent"(deque, 최신이 앞)}

    def _load(self, source):
        c = self.cache.get(source)
        if c is None:
            r = self.db.execute("SELECT at FROM resets WHERE source=?", (source,)).fetchone()
            since = r[0] if r else 0.0
            counts = {"approach": 0, "away": 0}
            for d, n in self.db.execute("SELECT dir, COUNT(*) FROM events WHERE source=? AND wall>=? GROUP BY dir", (source, since)):
                counts[d] = n
            rows = self.db.execute("SELECT id, wall, t_video, track, dir, cls, color, state, speed, sec_speed FROM events "
                                   "WHERE source=? AND wall>=? ORDER BY id DESC LIMIT ?", (source, since, self.RECENT)).fetchall()
            recent = deque(({"_db": i, "wall": time.strftime("%H:%M:%S", time.localtime(w)), "t": tv, "id": tk, "dir": d, "cls": cl,
                             "color": co, "state": st, "speed": sp, "sec_speed": ss}
                            for i, w, tv, tk, d, cl, co, st, sp, ss in rows), maxlen=self.RECENT)
            c = self.cache[source] = {"since": since, "counts": counts, "recent": recent}
        return c

    def add(self, source, run, ev):
        """새 통과. ev 는 분석기의 이벤트 dict (이후 속도·차종이 다듬어지면 update 로 반영)."""
        with self.lock:
            c = self._load(source)
            cur = self.db.execute("INSERT INTO events (source, wall, run, t_video, track, dir, cls, color, state, speed, sec_speed) "
                                  "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                                  (source, time.time(), run, ev.get("t"), ev.get("id"), ev["dir"], ev.get("cls"), ev.get("color"),
                                   ev.get("state"), ev.get("speed"), ev.get("sec_speed")))
            ev["_db"] = cur.lastrowid
            c["counts"][ev["dir"]] = c["counts"].get(ev["dir"], 0) + 1
            c["recent"].appendleft(ev)

    def update(self, ev):
        """차가 화면을 떠날 때 최종 차종·색·속도로 갱신."""
        if ev.get("_db") is None:
            return
        with self.lock:
            self.db.execute("UPDATE events SET cls=?, color=?, state=?, speed=?, sec_speed=? WHERE id=?",
                            (ev.get("cls"), ev.get("color"), ev.get("state"), ev.get("speed"), ev.get("sec_speed"), ev["_db"]))

    def reset(self, source):
        with self.lock:
            now = time.time()
            self.db.execute("INSERT OR REPLACE INTO resets (source, at) VALUES (?, ?)", (source, now))
            self.cache[source] = {"since": now, "counts": {"approach": 0, "away": 0}, "recent": deque(maxlen=self.RECENT)}

    def view(self, source):
        """화면용: 누적 대수, 최근 통과 목록, 초기화 시각."""
        with self.lock:
            c = self._load(source)
            return (dict(c["counts"]), [{k: v for k, v in e.items() if k != "_db"} for e in c["recent"]],
                    time.strftime("%m-%d %H:%M", time.localtime(c["since"])) if c["since"] else None)


COUNTS_DB = os.path.join(BASE, "data", "counts.db")
