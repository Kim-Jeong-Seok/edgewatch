"""국가교통정보센터(ITS) 오픈API 실시간 CCTV.

- 인증키: its_key.txt (권한 600, 브라우저·로그에 절대 노출하지 않음)
- 스트림 주소(HLS)에는 인증키가 인코딩돼 있고 약 2시간 뒤 만료됨 → 주소는 서버 안에서만 쓰고, 연결할 때마다 새로 받음
- 소스 이름 형식: "cctv:<ex|its>:<CCTV 이름>"  (ex = 고속도로, its = 국도)
"""
import json
import os
import threading
import time
import urllib.parse
import urllib.request

import collections
import re
import tempfile

import cv2

from paths import BASE  # noqa: E402  인증키는 프로젝트 폴더에 둠

KEY_FILE = os.path.join(BASE, "its_key.txt")
API = "https://openapi.its.go.kr:9443/cctvInfo"
KOREA = {"minX": 124.0, "maxX": 132.0, "minY": 33.0, "maxY": 39.0}
ROAD_KO = {"ex": "고속도로", "its": "국도"}
PREFIX = "cctv:"
LIST_TTL = 600  # 목록 캐시(초) — 주소 만료(2시간)보다 충분히 짧게
START_BACK = 2  # 처음엔 끝에서 2번째 조각부터 재생 → 조각 1개(약 15초)가 늘 미리 받아져 있음
POLL_S = 3.0    # 재생 목록 확인 주기(초)
SHM = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()  # 조각은 메모리 디스크에 잠깐 둠

_lock = threading.Lock()
_cache = {"t": 0.0, "items": [], "error": None}


def has_key():
    return os.path.isfile(KEY_FILE)


def _key():
    with open(KEY_FILE, encoding="utf-8") as f:
        return f.read().strip()


def _fetch(road):
    q = urllib.parse.urlencode({"apiKey": _key(), "type": road, "cctvType": 1, "getType": "json", **KOREA})
    with urllib.request.urlopen(f"{API}?{q}", timeout=20) as r:
        data = json.load(r).get("response", {}).get("data") or []
    if isinstance(data, dict):
        data = [data]
    return [{"source": f"{PREFIX}{road}:{d['cctvname'].strip()}", "name": d["cctvname"].strip(), "road": road,
             "x": d.get("coordx"), "y": d.get("coordy"), "url": d.get("cctvurl")}
            for d in data if d.get("cctvname") and d.get("cctvurl")]


def cctv_list(force=False):
    """전국 실시간 CCTV 목록 (주소 포함 — 서버 안에서만 사용)."""
    with _lock:
        if not force and _cache["items"] and time.time() - _cache["t"] < LIST_TTL:
            return _cache["items"]
    if not has_key():
        return []
    try:
        items, seen = [], set()
        for road in ("ex", "its"):
            for it in _fetch(road):
                if it["source"] not in seen:  # 같은 이름이 두 번 오면 앞의 것만
                    seen.add(it["source"])
                    items.append(it)
        with _lock:
            _cache.update(t=time.time(), items=items, error=None)
    except Exception as e:  # 네트워크·API 오류 → 이전 목록 유지
        with _lock:
            _cache["error"] = f"{type(e).__name__}"
        print(f"CCTV 목록 받기 실패: {type(e).__name__}", flush=True)
    with _lock:
        return _cache["items"]


def public_list(q="", limit=60):
    """브라우저용 목록: 주소(인증키 포함)는 빼고 이름·도로·좌표만."""
    words = q.split()
    out = [{"source": it["source"], "name": it["name"], "road": ROAD_KO.get(it["road"], it["road"]), "x": it["x"], "y": it["y"]}
           for it in cctv_list() if all(w.lower() in it["name"].lower() for w in words)]
    return out[:limit], len(out)


def is_cctv(src):
    return str(src).startswith(PREFIX)


def exists(src):
    return any(it["source"] == src for it in cctv_list())


def stream_url(src, fresh=True):
    for it in cctv_list(force=fresh):
        if it["source"] == src:
            return it["url"]
    return None


class LiveCapture:
    """실시간 CCTV 읽기 (cv2.VideoCapture 와 같은 꼴로 씀).

    HLS 는 15초짜리 조각(.ts)으로 옴. FFmpeg 에 주소를 그대로 주면 조각을 다 읽은 뒤에야 다음 조각을 받기 시작해서
    조각 경계마다 1~4초씩 멈춤. 그래서
      - 받기 스레드: 재생 목록을 3초마다 확인해 새 조각을 미리 받아 메모리 디스크에 둠 (압축된 채라 조각당 약 4MB)
      - 재생 스레드: 받아 둔 조각을 순서대로 풀어서 스트림 시각대로(실시간 속도) 최신 프레임만 보관
    처음엔 끝에서 2번째 조각부터 재생 → 실제보다 약 15~30초 늦게 보이지만 끊기지 않음.
    주소(인증 포함)는 약 2시간 뒤 만료 → 오류가 나면 API 에서 주소를 새로 받아 다시 시작.
    read() 는 아직 안 가져간 새 프레임을 돌려줌 (처리가 느리면 중간 프레임은 버림).
    """

    def __init__(self, source):
        self.source = source
        self.cond = threading.Condition()
        self.frame, self.t, self.seq, self.taken = None, 0.0, 0, 0
        self.fps = 30.0
        self.status = "연결 중"
        self.reconnects = 0
        self.dropped = 0
        self.stalls = 0
        self._stop = False
        self._t0 = time.time()
        self._last_t = 0.0
        self._segs = collections.deque()   # 받아 둔 조각: (순번, 길이초, 파일)
        self._seg_cond = threading.Condition()
        self._gen = 0                      # 다시 연결할 때마다 증가 (이전 받기 스레드는 스스로 끝남)
        threading.Thread(target=self._play, daemon=True, name="cctv-play").start()

    # --- cv2.VideoCapture 호환 ---
    def isOpened(self):
        return not self._stop

    def get(self, prop):
        return self.fps if prop == cv2.CAP_PROP_FPS else 0.0

    def grab(self):
        return True

    def read(self, timeout=15.0):
        with self.cond:
            ok = self.cond.wait_for(lambda: self._stop or self.seq != self.taken, timeout)
            if not ok or self._stop:
                return False, None
            self.dropped += max(0, self.seq - self.taken - 1)
            self.taken = self.seq
            return True, self.frame

    def release(self):
        self._stop = True
        with self.cond:
            self.cond.notify_all()
        with self._seg_cond:
            self._seg_cond.notify_all()

    # --- 받기 ---
    @staticmethod
    def _get(url, timeout=10):
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read(), r.geturl()

    def _media_playlist(self):
        """API 주소(마스터 목록) → 실제 조각 목록 주소."""
        url = stream_url(self.source)
        if not url:
            raise RuntimeError("목록에서 CCTV를 못 찾음")
        body, final = self._get(url)
        text = body.decode("utf-8", "replace")
        if "#EXT-X-STREAM-INF" in text:  # 화질별 목록 → 첫 번째
            sub = next(l.strip() for l in text.splitlines() if l.strip() and not l.startswith("#"))
            return urllib.parse.urljoin(final, sub)
        return final

    @staticmethod
    def _parse(text, base):
        seq0 = int((re.search(r"#EXT-X-MEDIA-SEQUENCE:(\d+)", text) or [0, 0])[1])
        out, dur = [], None
        for line in text.splitlines():
            line = line.strip()
            if line.startswith("#EXTINF:"):
                dur = float(line[8:].split(",")[0])
            elif line and not line.startswith("#") and dur is not None:
                out.append((seq0 + len(out), dur, urllib.parse.urljoin(base, line)))
                dur = None
        return out

    def _fetch_loop(self, gen):
        media, nxt, fails = None, None, 0
        while not self._stop and gen == self._gen:
            try:
                if media is None:
                    media = self._media_playlist()
                body, final = self._get(media)
                segs = self._parse(body.decode("utf-8", "replace"), final)
                if not segs:
                    raise RuntimeError("조각 없음")
                if nxt is None or nxt < segs[0][0] or nxt > segs[-1][0] + 1:  # 처음 또는 너무 밀림 → 끝 근처부터
                    nxt = segs[max(0, len(segs) - START_BACK)][0]
                for sq, dur, url in segs:
                    if sq < nxt or self._stop or gen != self._gen:
                        continue
                    data, _ = self._get(url, timeout=30)
                    path = os.path.join(SHM, f"cctv_{os.getpid()}_{gen}_{sq}.ts")
                    with open(path, "wb") as f:
                        f.write(data)
                    with self._seg_cond:
                        self._segs.append((sq, dur, path))
                        while len(self._segs) > 6:  # 재생이 너무 밀리면 오래된 조각 버림
                            os.remove(self._segs.popleft()[2])
                        self._seg_cond.notify_all()
                    nxt = sq + 1
                fails = 0
            except Exception as e:
                fails += 1
                self.status = f"받기 오류({type(e).__name__}) · 다시 시도 중"
                if fails >= 3:  # 주소 만료 등 → API 에서 주소를 새로 받음
                    media, fails = None, 0
                    self.reconnects += 1
                time.sleep(min(2.0 * fails + 1, 10))
                continue
            time.sleep(POLL_S)

    # --- 재생 ---
    def _publish(self, frame, t):
        t = max(t, self._last_t + 1e-3)  # 시각은 앞으로만
        self._last_t = t
        with self.cond:
            self.frame, self.t = frame, t
            self.seq += 1
            self.cond.notify_all()

    def _next_segment(self, timeout):
        with self._seg_cond:
            if not self._seg_cond.wait_for(lambda: self._stop or self._segs, timeout):
                return None
            return None if self._stop else self._segs.popleft()

    def _play(self):
        self._gen += 1
        threading.Thread(target=self._fetch_loop, args=(self._gen,), daemon=True, name="cctv-fetch").start()
        base, offset = None, 0.0   # 재생 시각 = base + offset(앞 조각 길이 합) + 조각 안 시각
        while not self._stop:
            seg = self._next_segment(timeout=40)
            if seg is None:
                if self._stop:
                    break
                self.status = "조각을 못 받음 · 다시 연결 중"
                self._gen += 1   # 받기 스레드를 새로 (주소도 새로)
                self.reconnects += 1
                threading.Thread(target=self._fetch_loop, args=(self._gen,), daemon=True, name="cctv-fetch").start()
                base = None
                continue
            sq, dur, path = seg
            cap = cv2.VideoCapture(path, cv2.CAP_FFMPEG)
            self.fps = cap.get(cv2.CAP_PROP_FPS) or self.fps
            pts0, last_pts = None, 0.0
            while not self._stop:
                ok, frame = cap.read()
                if not ok:
                    break
                pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if pts0 is None:
                    pts0 = pts
                local = max(0.0, pts - pts0)
                last_pts = local
                now = time.time()
                if base is None:
                    base, offset = now - local, 0.0
                lead = base + offset + local - now
                if lead > 0:
                    time.sleep(min(lead, 1.0))
                elif lead < -1.0:  # 조각이 늦게 와서 밀림 → 기준을 다시 잡음
                    self.stalls += 1
                    base = now - offset - local
                self.status = "실시간"
                self._publish(frame, base + offset + local - self._t0)
            cap.release()
            try:
                os.remove(path)
            except OSError:
                pass
            offset += max(dur, last_pts + 1.0 / self.fps)  # 다음 조각은 이 조각 바로 뒤에 이어서
        with self._seg_cond:  # 정리
            while self._segs:
                try:
                    os.remove(self._segs.popleft()[2])
                except OSError:
                    pass
