"""처리 스레드: 소스를 열어 프레임마다 파이프라인을 돌리고 결과를 공유 상태·저장소에 반영. 오류가 나도 다시 시작."""
from collections import deque
import os
import time
import traceback
import cv2
from core import scoring as gt_score
from engine import its_cctv
from core.vehicles import VEHICLES
from engine.packs import PackError, pack_mtime
from engine.pipeline import Pipeline
from engine.sources import open_source
from paths import BASE
from runtime.context import autocal_buf, health, renderer, state, store
from runtime.health import log
from storage.config import RESTART_KEYS


def store_sink(source, run):
    """분석기 → 누적 저장소. DB 오류(디스크 가득 등)가 처리를 멈추지 않게 기록만 남김."""
    def sink(kind, ev):
        try:
            if kind == "new":
                store.add(source, run, ev)
            else:
                store.update(ev)
        except Exception as e:  # noqa: BLE001
            print(time.strftime("[%m-%d %H:%M:%S]"), "카운트 저장 오류:", e, flush=True)
    return sink


class LatencyStats:
    """최근 프레임들의 단계별 처리 시간(ms). 추론 프레임과 예측 프레임을 따로 집계."""

    STAGES = ("read", "infer", "analyze", "draw", "encode", "total")

    def __init__(self, n=60):
        self.q = {"det": deque(maxlen=n), "pred": deque(maxlen=n), "all": deque(maxlen=n)}

    def add(self, kind, ms):
        self.q[kind].append(ms)
        self.q["all"].append(ms["total"])

    def summary(self):
        out = {}
        for kind in ("det", "pred"):
            rows = self.q[kind]
            out[kind] = {s: round(sum(r[s] for r in rows) / len(rows), 1) for s in self.STAGES} if rows else None
        tot = sorted(self.q["all"])
        if tot:
            out["avg"] = round(sum(tot) / len(tot), 1)
            out["p95"] = round(tot[min(len(tot) - 1, int(len(tot) * 0.95))], 1)
            out["max"] = round(tot[-1], 1)
        return out


def track_meta(det, info, t, src, run, detected, names=VEHICLES):
    """보기 화면용 프레임별 추적 데이터 (브라우저가 원본 영상 위에 그림)."""
    objs = []
    for i, inf in enumerate(info):
        x1, y1, x2, y2 = (round(float(v), 1) for v in det.xyxy[i])
        cid = int(det.class_id[i]) if det.class_id is not None and len(det.class_id) > i else -1
        objs.append({"id": int(det.tracker_id[i]), "cls": inf.get("cls") or names.get(cid, ""), "b": [x1, y1, x2, y2],
                     "dir": inf["dir"], "sp": None if inf["speed"] is None else round(inf["speed"], 1),
                     "in": bool(inf["inside"]), "st": inf.get("state"), "still": None if inf.get("still") is None else int(inf["still"]),
                     "col": inf.get("color")})
    return {"type": "f", "t": round(t, 4), "src": src, "run": run, "det": bool(detected), "objs": objs}


def worker():
    """처리 스레드. 어떤 오류가 나도 스레드가 죽지 않고 소스를 다시 열어 이어감 (예전엔 오류 한 번에 화면이 멈춤)."""
    pipe = None
    while True:
        try:
            pipe = _worker_session(pipe)
        except Exception:  # noqa: BLE001
            health.errors += 1
            log(f"처리 오류 (#{health.errors}) — 2초 뒤 다시 시작:\n" + traceback.format_exc())
            _release_cur_cap()
            if health.errors % 5 == 0:
                pipe = None  # 같은 오류가 되풀이되면 모델까지 새로 로딩
            time.sleep(2)


_run_counter = [0]
_cur_cap = [None]


def _release_cur_cap():
    cap, _cur_cap[0] = _cur_cap[0], None
    if cap is not None:
        try:
            cap.release()
        except Exception:  # noqa: BLE001
            pass


def _worker_session(pipe):
    """소스 하나를 처음부터 끝까지 (또는 설정이 바뀔 때까지) 처리. 다음에 쓸 pipe 를 돌려줌."""
    run = _run_counter
    cfg, ver = state.get_cfg()
    pack = cfg.get("pack", "traffic")
    if (pipe is None or pipe.model_path != cfg["model"] or pipe.threads != int(cfg.get("ncnn_threads", 3))
            or pipe.pack.name != pack or pipe.pack.mtime != pack_mtime(pack)):
        try:
            pipe = Pipeline(cfg)      # 팩·모델·스레드가 바뀔 때만 다시 로딩 (pack.yaml 을 고쳐도 다시 읽음)
        except PackError as e:        # 팩 설정 문제 (모델 없음 등) — 짧게 알리고 잠시 뒤 다시 확인
            health.idle_reason = f"팩 오류: {e}"
            log(f"팩 '{pack}' 을 쓸 수 없어요: {e}")
            time.sleep(5)
            return None
    else:
        pipe.configure(cfg)
    pipe.reset()

    cap, is_file, fps = open_source(cfg["source"])
    _cur_cap[0] = cap  # 오류로 빠져나가도 worker 가 닫을 수 있게 (CCTV 읽기 스레드가 남지 않게)
    health.source = cfg["source"]
    if not cap.isOpened():
        log(f"소스를 열 수 없음: {cfg['source']}")
        time.sleep(2)
        return pipe
    stride = max(1, int(cfg["stride"]))  # 라이브 카메라도 버려서 지연이 쌓이지 않게
    n_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT) if is_file else 0
    duration = round(n_frames / fps, 1) if n_frames > 0 else None
    idx, t_start = -1, time.time()
    out_times, det_times = deque(maxlen=30), deque(maxlen=30)
    lat = LatencyStats()
    # 누적 저장소 키: 교통 팩은 예전처럼 소스 이름 그대로, 다른 팩은 "팩:소스" 로 따로 셈
    skey = cfg["source"] if pipe.pack.name == "traffic" else f"{pipe.pack.name}:{cfg['source']}"
    gt_file = gt_score.gt_path_for(BASE, cfg["source"]) if is_file and pipe.pack.scoring else None
    gt = gt_score.load_gt(gt_file) if gt_file else None
    acc, acc_at = None, -1.0
    run[0] += 1        # 재생 회차 — 영상이 처음으로 돌아가거나 바뀌면 브라우저가 버퍼를 비움
    pipe.an.sink = store_sink(skey, run[0])  # 통과 기록은 누적 저장소로 (영상 반복·재시작에도 유지)
    geom_sent, geom = None, None

    while True:
        with state.lock:
            paused, new_ver = state.paused, state.cfg_version
            if state.reset_requested:
                pipe.an.reset()
                store.reset(skey)  # '카운트 초기화' 를 눌렀을 때만 누적값이 0 이 됨
                state.reset_requested = False
        if new_ver != ver:  # 설정 변경 반영
            new_cfg, ver = state.get_cfg()
            if any(new_cfg[k] != cfg[k] for k in RESTART_KEYS):
                break
            cfg = new_cfg
            pipe.configure(cfg)
            pipe.an.reset()
        if paused:
            health.idle_reason = "일시정지"
            time.sleep(0.05)
            t_start = time.time() - (idx / fps if is_file else 0)
            continue
        health.idle_reason = None

        p_read = time.perf_counter()
        live = isinstance(cap, its_cctv.LiveCapture)  # 최신 프레임만 주므로 건너뛰기(stride) 불필요
        for _ in range(0 if live else stride - 1):
            cap.grab()
        ok, frame = cap.read()
        if not ok:
            if is_file:
                break  # 영상 끝 → 처음부터 다시 (카운트 초기화)
            time.sleep(0.1)
            continue
        idx += stride
        t_video = idx / fps if is_file else cap.t if live else time.time() - t_start  # CCTV 는 스트림 시각
        read_ms = (time.perf_counter() - p_read) * 1000

        with state.lock:
            need_dbg, need_raw, need_model = (state.clients[k] > 0 for k in ("dbg", "raw", "model"))
        det, info, detected, ms = pipe.step(frame, t_video)
        health.frames += 1
        health.last_frame = time.time()
        if detected and pipe.pack.analyzer == "line_count":  # 자동 보정은 차량 궤적으로 함
            autocal_buf.feed(cfg["source"], frame, det, t_video)
        if geom_sent != (pipe.an.geom_ver, frame.shape):
            geom_sent = (pipe.an.geom_ver, frame.shape)
            geom = {**pipe.an.geometry(), "w": frame.shape[1], "h": frame.shape[0],
                    "src": cfg["source"], "is_file": is_file}
            state.set_geom(geom)
        p_enc = time.perf_counter()
        now = time.time()
        out_times.append(now)
        if detected:
            det_times.append(now)
        rate = lambda q: (len(q) - 1) / (q[-1] - q[0]) if len(q) > 1 and q[-1] > q[0] else 0.0
        out_fps, det_fps = rate(out_times), rate(det_times)
        meta = track_meta(det, info, t_video, cfg["source"], run[0], detected, pipe.names)
        if need_dbg or need_raw or (need_model and detected):  # 그리기·인코딩은 렌더 스레드로 — 필요한 값만 넘김
            renderer.submit({
                "frame": frame, "geom": geom, "dbg": need_dbg, "raw": need_raw,
                "model_view": pipe.model_view() if need_model and detected else None,  # 다음 추론 전에 복사해 둠
                "objs": [dict(o, trail=inf["trail"]) for o, inf in zip(meta["objs"], info)],
                "fps_text": f"{out_fps:.1f} FPS (det {det_fps:.1f})",
                "stream_width": int(cfg.get("stream_width", 1280)), "jpeg_quality": int(cfg.get("jpeg_quality", 80)),
                "infer_hw": pipe.imgsz, "crop": pipe.crop_used,
            })
        p_done = time.perf_counter()
        ms.update(read=read_ms, encode=0.0, total=(p_done - p_read) * 1000)
        lat.add("det" if detected else "pred", ms)
        if gt is not None and (time.time() - acc_at > 1.0 or acc is None):  # 정답이 있는 영상이면 1초마다 채점
            acc_at = time.time()
            sc = gt_score.score(gt, pipe.an.all_events, now=t_video, since=pipe.an.t_first)
            acc = {k: sc[k] for k in ("gt", "pred", "tp", "precision", "recall", "f1")}
            acc.update(wrong_dir=len(sc["wrong_dir"]), missed=[g["t"] for g in sc["missed"]],
                       extra=[float(e["t"]) for e in sc["extra"]], total_gt=sum(1 for g in gt if g["dir"] != "ignore"),
                       file=os.path.relpath(gt_file, BASE))
        latency = lat.summary()
        r_ms = renderer.avg()  # 렌더 스레드에서 병렬로 걸린 시간 (합계에는 안 들어감)
        for kind in ("det", "pred"):
            if latency.get(kind):
                latency[kind].update(r_ms)
        latency["render_dropped"] = renderer.dropped
        counts_total, recent_events, counts_since = store.view(skey)
        stats = {
            "latency": latency,
            "fps": round(out_fps, 1), "det_fps": round(det_fps, 1),
            # 최근 처리 속도가 영상 원래 속도의 몇 배인지 (1 이상이면 실시간을 따라감)
            "rt_ratio": round(out_fps * stride / fps, 2) if is_file else None,
            "counts": counts_total,
            "counts_since": counts_since,
            "in_zone": sum(1 for i in info if i["inside"]),
            "states": {k: sum(1 for i in info if i.get("state") == k) for k in ("moving", "slow", "halt", "stopped", "parked")},
            "color_off": pipe.an.color_off,
            "events": recent_events,
            "video_t": round(t_video, 1),
            "duration": duration,
            "source": cfg["source"],
            "accuracy": acc,
            "profile_inherited": cfg.get("profiles", {}).get(cfg["source"], {}).get("inherited", False),
            "model": pipe.model_path,
            "pack": pipe.pack.ui(),
            "alerts": pipe.an.alert_status(t_video) if hasattr(pipe.an, "alert_status") else [],
            "is_file": is_file,
            "live": {"status": cap.status, "reconnects": cap.reconnects, "dropped": cap.dropped} if live else None,
            "viewers": dict(state.clients),
        }
        state.publish(frame, stats, meta)

        # 파일 소스는 실제 재생 속도보다 빠르게 돌지 않게
        if is_file and cfg.get("realtime", True):
            ahead = t_video - (time.time() - t_start)
            if ahead > 0:
                time.sleep(ahead)
    cap.release()
    _cur_cap[0] = None
    return pipe
