import time
import threading
import cv2
import supervision as sv
from flask import Flask, Response
from ultralytics import YOLO

SOURCE = "clip.mp4"            # 전체는 "sample.mp4"
MODEL = "yolo11n_ncnn_model"
VEHICLES = [2, 3, 5, 7]
STRIDE = 2
LINE_START = (480, 490)
LINE_END = (1090, 490)

app = Flask(__name__)
latest = {"jpg": None}

def worker():
    model = YOLO(MODEL, task="detect")
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()
    line_annotator = sv.LineZoneAnnotator()
    t0, n = time.time(), 0
    while True:  # 영상이 끝나면 처음부터 반복 (카운트도 초기화)
        line = sv.LineZone(start=sv.Point(*LINE_START), end=sv.Point(*LINE_END),
                           triggering_anchors=[sv.Position.CENTER])
        model.predictor = None  # 트래커 상태 초기화
        for r in model.track(source=SOURCE, imgsz=320, classes=VEHICLES, conf=0.3,
                             tracker="bytetrack.yaml", vid_stride=STRIDE,
                             stream=True, verbose=False, persist=True):
            det = sv.Detections.from_ultralytics(r)
            if r.boxes.id is not None:
                det.tracker_id = r.boxes.id.int().cpu().numpy()
                line.trigger(det)
                labels = [f"#{i}" for i in det.tracker_id]
            else:
                labels = []
            frame = box_annotator.annotate(r.orig_img.copy(), det)
            if labels:
                frame = label_annotator.annotate(frame, det, labels=labels)
            frame = line_annotator.annotate(frame, line)
            n += 1
            cv2.putText(frame, f"{n/(time.time()-t0):.1f} FPS", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                latest["jpg"] = buf.tobytes()

def gen():
    while True:
        if latest["jpg"] is not None:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + latest["jpg"] + b"\r\n")
        time.sleep(0.05)

@app.route("/")
def index():
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

threading.Thread(target=worker, daemon=True).start()
app.run(host="0.0.0.0", port=8000, threaded=True)
