import time
import cv2
import supervision as sv
from ultralytics import YOLO

SOURCE = "clip.mp4"
MODEL = "yolo11n_ncnn_model"
VEHICLES = [2, 3, 5, 7]        # car, motorcycle, bus, truck
STRIDE = 2                     # 30fps 영상을 15fps로 처리
LINE_START = (450, 470)
LINE_END = (1000, 470)

cap = cv2.VideoCapture(SOURCE)
fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()

model = YOLO(MODEL, task="detect")
line = sv.LineZone(start=sv.Point(*LINE_START), end=sv.Point(*LINE_END), triggering_anchors=[sv.Position.CENTER])
box_annotator = sv.BoxAnnotator()
line_annotator = sv.LineZoneAnnotator()

out = cv2.VideoWriter("result.mp4", cv2.VideoWriter_fourcc(*"mp4v"),
                      fps / STRIDE, (w, h))

t0 = time.time()
n = 0
for result in model.track(source=SOURCE, imgsz=320, classes=VEHICLES, conf=0.3,
                          tracker="bytetrack.yaml", vid_stride=STRIDE,
                          stream=True, verbose=False):
    det = sv.Detections.from_ultralytics(result)
    if result.boxes.id is not None:
        det.tracker_id = result.boxes.id.int().cpu().numpy()
        line.trigger(det)
    frame = box_annotator.annotate(result.orig_img.copy(), det)
    frame = line_annotator.annotate(frame, line)
    out.write(frame)

    n += 1
    if n == 1:
        cv2.imwrite("preview.jpg", frame)
    if n % 50 == 0:
        print(f"{n}프레임 | {n/(time.time()-t0):.1f} FPS | "
              f"in={line.in_count} out={line.out_count}", flush=True)

out.release()
print(f"완료: in={line.in_count}, out={line.out_count}, "
      f"처리 {n}프레임, {time.time()-t0:.0f}초")
