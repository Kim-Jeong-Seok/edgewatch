"""웹 서버 (Flask): 화면, 스트림, 설정·통계·보정 API."""
import json
import math
import os
import queue
import time
import traceback
from flask import Flask
from flask import Response
from flask import abort
from flask import jsonify
from flask import request
from flask import send_file
from flask import send_from_directory
import cv2
from core import autocalib
from engine import preprocess
from engine import its_cctv
from engine.models import list_models, list_trackers
from engine.packs import PackError, list_packs, load_pack
from engine.sources import list_sources
from paths import BASE
from runtime.autocal_buffer import AutoCalBuffer
from runtime.context import autocal_buf, state, sysmon


app = Flask(__name__, static_folder=os.path.join(BASE, "web", "static"))


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/stream")
def stream():
    """MJPEG. 기본은 디버그 화면(서버가 그린 오버레이), ?raw=1 은 오버레이 없는 원본(카메라 보기 화면용),
    ?model=1 은 모델이 실제로 받은 입력 화면(PNG, 추론한 프레임마다)."""
    kind = "raw" if request.args.get("raw") == "1" else "model" if request.args.get("model") == "1" else "dbg"
    attr = {"raw": "jpg_raw", "model": "jpg_model", "dbg": "jpg"}[kind]
    ctype = b"image/png" if kind == "model" else b"image/jpeg"

    def gen():
        with state.lock:
            state.clients[kind] += 1
        try:
            last = -1
            while True:
                with state.cond:
                    state.cond.wait_for(lambda: state.jpg_id != last and getattr(state, attr) is not None, timeout=1.0)
                    jpg = getattr(state, attr)
                    if jpg is None or state.jpg_id == last:  # 첫 프레임 전이거나 새 프레임 없음
                        continue
                    last = state.jpg_id
                yield b"--frame\r\nContent-Type: " + ctype + b"\r\n\r\n" + jpg + b"\r\n"
        finally:  # 브라우저가 연결을 끊으면 시청자 수에서 뺌
            with state.lock:
                state.clients[kind] -= 1
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/tracks")
def api_tracks():
    """보기 화면용 추적 데이터 스트림 (Server-Sent Events). 처리한 프레임마다 1개."""
    q = queue.Queue(maxsize=300)
    with state.lock:
        state.subs.append(q)
        geom = state.geom

    def gen():
        try:
            yield "retry: 2000\n\n"
            if geom:
                yield "data: " + json.dumps({"type": "geom", **geom}, separators=(",", ":")) + "\n\n"
            while True:
                try:
                    yield "data: " + q.get(timeout=10) + "\n\n"
                except queue.Empty:
                    yield ": keepalive\n\n"
        finally:
            with state.lock:
                if q in state.subs:
                    state.subs.remove(q)
    return Response(gen(), mimetype="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route("/video/<path:name>")
def video_file(name):
    """보기 화면용 원본 영상 파일 (브라우저가 직접 재생, 구간 요청 지원)."""
    if name not in [v["path"] for v in list_sources()]:
        abort(404)
    return send_file(os.path.join(BASE, name), conditional=True, mimetype="video/mp4" if name.lower().endswith((".mp4", ".m4v", ".mov")) else None)


@app.route("/snapshot.jpg")
def snapshot():
    """보정 편집용: 오버레이 없는 원본 프레임."""
    with state.lock:
        raw = state.raw
    if raw is None:
        return "no frame yet", 503
    ok, buf = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return Response(buf.tobytes(), mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.route("/api/config", methods=["GET", "POST"])
def api_config():
    if request.method == "POST":
        patch = request.get_json(force=True)
        err = validate(patch)
        if err:
            return jsonify({"error": err}), 400
        return jsonify(state.update_cfg(patch))
    return jsonify(state.get_cfg()[0])


def validate(p):
    c = p.get("calib", {})
    if "points" in c and (len(c["points"]) != 4 or any(len(pt) != 2 for pt in c["points"])):
        return "보정점은 4개여야 해요"
    for k in ("width_m", "length_m"):
        if k in c and float(c[k]) <= 0:
            return "실제 거리는 0보다 커야 해요"
    # 보정 방식: manual = 점 4개 직접, auto = 카메라 설치값으로 점을 계산 (계산은 브라우저가 하고 서버는 점만 씀)
    if c.get("mode", "manual") not in ("manual", "auto"):
        return "보정 방식은 manual 또는 auto 여야 해요"
    cam = c.get("camera")
    if cam is not None:
        try:
            if float(cam["height"]) <= 0 or not 1 <= float(cam["hfov"]) <= 170:
                return "카메라 높이는 0보다, 화각은 1~170° 여야 해요"
        except (KeyError, TypeError, ValueError):
            return "카메라 설치값이 올바르지 않아요"
    z = p.get("zone", {})
    if "near_m" in z and "far_m" in z and float(z["near_m"]) >= float(z["far_m"]):
        return "감지 구역의 끝이 시작보다 멀어야 해요"
    poly = z.get("poly")
    if poly is not None:
        try:
            if len(poly) < 3 or len(poly) > 40 or any(len(q) != 2 for q in poly) or any(not math.isfinite(float(v)) for q in poly for v in q):
                return "구역 다각형은 점 3~40개여야 해요"
        except (TypeError, ValueError):
            return "구역 다각형 점이 올바르지 않아요"
    if "pack" in p:
        try:
            pk = load_pack(str(p["pack"]))
        except PackError as e:
            return str(e)
        p.setdefault("model", pk.model)  # 팩만 바꾸면 그 팩의 기본 모델로
        probs = pk.problems(p["model"])
        if probs:
            return f"'{pk.title}' 팩을 쓸 수 없어요: " + " / ".join(probs)
    if "model" in p and p["model"] not in [m["path"] for m in list_models()]:
        return "모델이 없어요"
    if "infer_filter" in p:
        f = p["infer_filter"]
        if not isinstance(f, list) or len(f) > 4 or any(x not in preprocess.FILTERS for x in f):
            return f"추론 전처리는 {', '.join(preprocess.FILTERS)} 중에서 골라야 해요"
    if "source" in p and its_cctv.is_cctv(p["source"]):
        if not its_cctv.exists(p["source"]):
            return "CCTV 목록에 없어요"
    elif "source" in p and not str(p["source"]).isdigit() and p["source"] not in [s["path"] for s in list_sources()]:
        return "영상 파일이 없어요"
    if "tracker" in p and p["tracker"] not in list_trackers():
        return "트래커 설정이 없어요"
    if "ncnn_threads" in p and not 1 <= int(p["ncnn_threads"]) <= 4:
        return "추론 스레드는 1~4 여야 해요"
    if "speed_lines" in p and (len(p["speed_lines"]) != 2 or abs(float(p["speed_lines"][1]) - float(p["speed_lines"][0])) < 1):
        return "구간 속도 선 A·B 는 1m 이상 떨어져야 해요"
    if "jpeg_quality" in p and not 30 <= int(p["jpeg_quality"]) <= 95:
        return "JPEG 품질은 30~95 여야 해요"
    if "stream_width" in p and not 320 <= int(p["stream_width"]) <= 1920:
        return "스트림 가로 크기는 320~1920 이어야 해요"
    for k in ("stride", "det_every"):
        if k in p and not 1 <= int(p[k]) <= 10:
            return f"{k} 는 1~10 이어야 해요"
    return None


@app.route("/api/options")
def api_options():
    return jsonify({"models": list_models(), "trackers": list_trackers(), "sources": list_sources(), "packs": list_packs()})


@app.route("/api/cctv")
def api_cctv():
    """실시간 CCTV 검색 (이름에 검색어가 모두 들어간 것). 주소·인증키는 보내지 않음."""
    if not its_cctv.has_key():
        return jsonify({"items": [], "total": 0, "error": "its_key.txt 가 없어요"})
    items, total = its_cctv.public_list(request.args.get("q", ""))
    return jsonify({"items": items, "total": total, "error": its_cctv._cache["error"]})


@app.route("/api/stats")
def api_stats():
    with state.lock:
        return jsonify({**state.stats, "paused": state.paused})


@app.route("/api/system")
def api_system():
    return jsonify(sysmon.data)


@app.route("/api/pause", methods=["POST"])
def api_pause():
    with state.lock:
        state.paused = bool(request.get_json(force=True).get("paused"))
        return jsonify({"paused": state.paused})


AUTOCAL_MIN_TRACKS = 12
AUTOCAL_PRIOR_HFOV_CCTV = 40.0   # 화각을 모를 때 가정: 도로 CCTV 는 줌을 당겨 30~45° 가 흔함
AUTOCAL_PRIOR_HFOV_LOCAL = 65.0  # USB·웹캠(ELP 등) 은 60~90° 가 흔함


@app.route("/api/autocalib", methods=["GET", "POST"])
def api_autocalib():
    """차선·차량 궤적으로 보정·구역 제안 (저장은 안 함 — 편집 화면에서 확인 후 '적용·저장')."""
    src, frames, tracks = autocal_buf.snapshot()
    cars = sum(1 for t in tracks if t["cls"] == "car" and len(t["pts"]) >= 6)
    status = {"source": src, "frames": len(frames), "tracks": len(tracks), "cars": cars,
              "need_frames": AutoCalBuffer.FRAMES // 2, "need_cars": AUTOCAL_MIN_TRACKS}
    if request.method == "GET":
        return jsonify(status)
    if len(frames) < AutoCalBuffer.FRAMES // 2 or cars < AUTOCAL_MIN_TRACKS:
        return jsonify({**status, "error": f"자료가 모자라요: 배경 {len(frames)}/{AutoCalBuffer.FRAMES // 2}장, "
                                           f"승용차 {cars}/{AUTOCAL_MIN_TRACKS}대. 편집을 닫고 차가 더 지나간 뒤 다시 눌러 주세요."}), 400
    road = "ex" if str(src).startswith("cctv:ex:") else "its" if str(src).startswith("cctv:its:") else "default"
    body = request.get_json(silent=True) or {}
    try:
        known = float(body["hfov"]) if body.get("hfov") not in (None, "") else None
    except (TypeError, ValueError):
        known = None
    if known is not None and not 10 <= known <= 150:
        return jsonify({**status, "error": "화각은 10~150° 사이로 넣어 주세요"}), 400
    prior = AUTOCAL_PRIOR_HFOV_CCTV if road != "default" else AUTOCAL_PRIOR_HFOV_LOCAL
    t0 = time.time()
    try:
        res, info = autocalib.propose(autocalib.median_background(frames), tracks, road_type=road,
                                      known_hfov=known, prior_hfov=prior)
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        return jsonify({**status, "error": f"자동 보정 계산 중 오류: {e}"}), 500
    info.pop("_g", None)
    info["seconds"] = round(time.time() - t0, 1)
    if res is None:
        return jsonify({**status, "info": info, "error": info.get("error", "자동 보정 실패")}), 400
    if known is not None:
        res["calib"]["hfov_hint"] = known  # 다음에 자동 보정할 때 입력칸에 미리 채움
    return jsonify({**status, "result": res, "info": info})


@app.route("/api/reset", methods=["POST"])
def api_reset():
    with state.lock:
        state.reset_requested = True
    return jsonify({"ok": True})
