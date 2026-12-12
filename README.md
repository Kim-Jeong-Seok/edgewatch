<h1 align="center">EdgeWatch</h1>

<p align="center">
  <b>라즈베리파이 한 대로 도로 교통량 세기</b><br>
  GPU 없이 CPU 만으로 차를 감지·추적해 방향별로 세는 엣지 AI 웹 애플리케이션
</p>

<p align="center">
  <img src="https://img.shields.io/badge/F1_score-96.6%25-2ea44f?style=flat-square" alt="F1 96.6%"> <img src="https://img.shields.io/badge/inference-78%20ms%2Fframe-1f6feb?style=flat-square" alt="inference 78 ms per frame"> <img src="https://img.shields.io/badge/realtime-15%20fps-1f6feb?style=flat-square" alt="realtime 15 fps"> <img src="https://img.shields.io/badge/GPU-none%20%C2%B7%20CPU%20only-6e7781?style=flat-square" alt="no GPU, CPU only">
</p>

<div align="center">

<table>
  <tr><td align="right"><b>AI · 비전</b></td><td><img src="https://img.shields.io/badge/YOLO11n-111F68?style=for-the-badge&logo=ultralytics&logoColor=white" alt="YOLO11n"> <img src="https://img.shields.io/badge/NCNN-0052D9?style=for-the-badge" alt="NCNN"> <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV"> <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy"> <img src="https://img.shields.io/badge/ByteTrack-6706CE?style=for-the-badge&logo=roboflow&logoColor=white" alt="ByteTrack"></td></tr>
  <tr><td align="right"><b>백엔드 · 웹</b></td><td><img src="https://img.shields.io/badge/Python%203.13-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.13"> <img src="https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask"> <img src="https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white" alt="SQLite"> <img src="https://img.shields.io/badge/JavaScript-F7DF1E?style=for-the-badge&logo=javascript&logoColor=black" alt="JavaScript"> <img src="https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white" alt="HTML5"></td></tr>
  <tr><td align="right"><b>하드웨어 · 운영</b></td><td><img src="https://img.shields.io/badge/Raspberry%20Pi%204-A22846?style=for-the-badge&logo=raspberrypi&logoColor=white" alt="Raspberry Pi 4"> <img src="https://img.shields.io/badge/Raspberry%20Pi%20OS-Debian%2013-A81D33?style=for-the-badge&logo=debian&logoColor=white" alt="Raspberry Pi OS Debian 13"> <img src="https://img.shields.io/badge/systemd-30D475?style=for-the-badge&logo=linux&logoColor=white" alt="systemd"></td></tr>
</table>

</div>

카메라·CCTV 영상에서 차를 찾아(YOLO11n) 따라가며(ByteTrack), 도로 위 **카운트 선을 지나는 차를 방향별로 세고**
속도·차종·색·정차/주차 여부를 기록합니다. 설정과 결과 확인은 모두 브라우저에서 합니다.

- Python으로 작성 / **GPU·NPU 없이 Raspberry Pi 4 CPU만으로** 실시간 동작
- 만든 방식: 코드 구현은 AI 코딩 도구(Claude Code)로 진행. 요구사항 정의, 라즈베리파이 배포·운영, 실측·정답 검수는 직접
- 입력: 영상 파일 · USB 카메라 · 국가교통정보센터 실시간 CCTV
- 화면: 브라우저 GUI (보정점·감지 구역·카운트 선을 화면 위에서 직접 맞춤)
- 정확도: 정답 46대 영상에서 **F1 96.6 %** (주간 98.4 % / 야간 92.9 %)
- **팩(pack)** 으로 용도 교체: 모델·클래스·규칙을 `pack.yaml` 하나로 묶어, 실행 중에 교통량 계수 ↔ 구역 감시 ↔ 홍수 감시로 바꿈

<p align="center">
  <img src="docs/images/demo.gif" width="720" alt="동작 화면: 차량 추적, 방향별 카운트, 속도 표시">
</p>

<sub>화면 속 차량 번호판은 검게 가렸고, 사람은 멀리 있는 장면만 골라 흐리게 처리했습니다.</sub>

---

## 결과

| 항목 | 값 |
|---|---|
| 하드웨어 | Raspberry Pi 4 (Cortex-A72 4코어), Raspberry Pi OS 13 (64비트) |
| 모델 | YOLO11n → NCNN 변환, 입력 192×320 |
| 정확도 | 46대(순방향 33 · 역방향 13) 중 F1 **96.6 %** — 주간 98.4 % / 야간 92.9 % |
| 속도 | 추론 1회 약 78 ms · 30fps 영상을 15 fps 로 실시간 처리(추론 초당 약 7.5회) · 오프라인 평가 약 19.8 fps |
| 측정 방법·한계 | [docs/OPTIMIZATION.md](docs/OPTIMIZATION.md) — 같은 영상으로 설정을 고르고 평가한 값입니다 |

<table>
<tr>
<td width="62%"><img src="docs/images/overlay.jpg" alt="디버그 화면"></td>
<td><img src="docs/images/model_input.png" alt="모델 입력 화면"></td>
</tr>
<tr>
<td><b>디버그 화면</b> — 노란 사다리꼴이 보정된 도로 구역(미터 눈금), 가로선 A·B 가 속도 측정 구간. 박스마다 트랙 ID·색·방향·속도와 지나온 궤적</td>
<td><b>모델이 실제로 보는 입력</b> — 1280×720 을 320×180 으로 줄여 320×192 에 넣은 이미지. 모델은 이만큼 거친 화면으로 차를 찾습니다</td>
</tr>
</table>

---

## 설치

라즈베리파이 4 (64비트 Raspberry Pi OS) 기준입니다. Python 3.11 이상이 필요합니다 (개발·검증은 3.13).

```bash
git clone https://github.com/Kim-Jeong-Seok/edgewatch.git ~/edgewatch
cd ~/edgewatch
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt    # ultralytics(PyTorch 포함)라 처음엔 시간이 걸림
.venv/bin/python tools/export_model.py        # YOLO11n 받아서 NCNN 192x320 으로 변환 → models/
.venv/bin/python app.py                       # 브라우저에서 http://<장치 이름 또는 IP>:8000
```

- 같은 공유기 안이면 `http://raspberrypi.local:8000` 처럼 **장치 이름**으로도 열립니다 (호스트 이름이 다르면 그 이름).
- 영상 파일은 프로젝트 폴더나 `videos/` 에 넣으면 목록에 나옵니다 (`.mp4 .avi .mkv .mov .m4v`).
- 한글이 네모로 보이면 `sudo apt install fonts-nanum`.

### 실시간 CCTV (선택)
국가교통정보센터 [오픈API](https://www.its.go.kr/opendata/)에서 인증키를 받아 한 줄로 저장합니다.

```bash
echo '발급받은_키' > its_key.txt && chmod 600 its_key.txt
```

- 키는 서버 안에서만 씁니다. 브라우저·로그로 내보내지 않고, 저장소에도 올라가지 않습니다 (`.gitignore` + 커밋 검사).
- API는 **월 호출 한도**가 있습니다. 목록은 6시간, 영상 주소는 90분 동안 다시 쓰고,
  한도를 넘으면 6시간 동안 부르지 않습니다. 화면에 "월간 API 호출 한도 초과 … (다음 시도 시각)"이 뜨면 기다리거나
  ITS 사이트에서 한도를 늘리세요.

### 부팅할 때 자동 실행 (systemd)
로그인하지 않아도 켜지고, 죽거나 멈추면 다시 켜지게 합니다.

```bash
mkdir -p ~/.config/systemd/user
cat > ~/.config/systemd/user/traffic-gui.service <<'EOF'
[Unit]
Description=EdgeWatch traffic counter (port 8000)
After=network-online.target
StartLimitIntervalSec=3600
StartLimitBurst=20

[Service]
WorkingDirectory=%h/edgewatch
Environment=TRAFFIC_SUPERVISED=1
ExecStart=%h/edgewatch/scripts/run_gui.sh
Restart=always
RestartSec=5
KillSignal=SIGINT

[Install]
WantedBy=default.target
EOF
systemctl --user daemon-reload
systemctl --user enable --now traffic-gui
sudo loginctl enable-linger $USER          # 로그인 안 해도 부팅 때 켜지게 (처음 한 번)
```

- 다시 시작: `systemctl --user restart traffic-gui` / 로그: `logs/` (최신은 `gui.log`)
- `TRAFFIC_SUPERVISED=1` 이면 처리가 3분 넘게 멈췄을 때 서버가 스스로 끝나고 systemd 가 다시 켭니다.
- 서비스로 돌고 있을 때 `app.py` 를 직접 실행하면 포트가 겹칩니다. 서비스를 먼저 멈추세요.

---

## 사용법

화면 위쪽에서 **영상을 고르고**, 처음 한 번 **보정·구역 편집** 에서 도로를 맞추면 그다음부터는 계속 셉니다.

1. **영상 고르기**: 맨 위 목록에서 영상 파일을 고르거나, CCTV 검색칸에 이름(예: `대원IC`)을 넣어 실시간 CCTV를 고릅니다.
   영상을 바꾸면 처음부터 재생하고 카운트가 초기화됩니다.
2. **보정·구역 편집** → **보정 (거리 계산 방법)** 에서 화면과 실제 도로를 맞춥니다. 방법은 셋입니다.
   - **수동 · 점 4개** (가장 정확): 실제 길이를 아는 도로 위 사각형의 네 꼭짓점을
     ① 가까운 왼쪽 → ② 가까운 오른쪽 → ③ 먼 오른쪽 → ④ 먼 왼쪽 순서로 맞추고 폭·길이(m)를 넣습니다.
     점을 끌어 옮기거나 [다시 찍기] 후 화면을 네 번 클릭합니다.
   - **자동 · 카메라 설치값**: 카메라 높이·기울기·화각을 넣으면 사각형을 계산합니다. 화각을 모르면 비워 둡니다
     (CCTV 40°, USB 카메라·영상 파일 65°로 가정).
   - **차선·차량으로 자동 보정**: 지나간 차들의 궤적과 크기로 차선 방향·도로 폭을 추정해 제안합니다.
3. **감지 구역 · 카운트 선**: 차를 볼 구역을 **사각형 (보정 기준)** 또는 **다각형 (직접 그리기)** 으로 정하고,
   카운트 선과 구간 속도 선 A·B 의 위치를 보정 ①② 기준 거리(m)로 넣습니다.
   다각형은 노란 점을 끌어 차선에 맞추고, 선분을 클릭하면 점 추가, 점을 우클릭(길게 누르기)하면 삭제입니다.
4. 화면에서 확인한 뒤 **[적용·저장]**. 저장하지 않으면 반영되지 않습니다.
   보정은 **영상마다 따로** 저장됩니다. 아직 보정하지 않은 영상은 다른 영상의 값을 임시로 쓰고 위쪽에 ⚠ 안내가 뜹니다.
5. 오른쪽 **차량 카운트** 에 순방향(다가옴)·역방향(멀어짐) 누적 수가, **최근 통과** 에 시각·ID·차종·방향·속도가 쌓입니다.
   카운트는 DB(`data/counts.db`)에 남아 재시작해도 이어집니다. 처음부터 다시 세려면 **[카운트 초기화]**.

### 화면 종류
- **보기 (원본 + 오버레이)**: 원본 영상 위에 브라우저가 박스·궤적을 그립니다. 가장 선명하고 서버 부담이 적습니다.
- **디버그 (추론 해상도)**: 서버가 추론 결과·보정 격자·구역을 그려 넣은 화면 (위 스크린샷 왼쪽).
- **모델 입력 (실제 추론 이미지)**: 모델에 들어가는 잘린·축소된 이미지 그대로 (위 스크린샷 오른쪽).
- 아무도 보지 않는 화면은 그리지 않아 CPU 를 아낍니다.

### 상태 (주행 · 서행 · 정차 · 주차)
도로교통법 제2조 정의를 그대로 씁니다: 잠깐 멈춤은 **일시정지**, 5분 이하 정지는 **정차**, 5분 넘으면 **주차**.
속도 문턱에 여유(히스테리시스)를 둬서 경계에서 깜빡이지 않고, 트랙 ID 가 바뀌어도 같은 자리면 정차 시작 시각을 이어받습니다.

### 추론 설정
**추론** 칸에서 바꾸고 **[적용·저장]** 하면 서버 재시작 없이 바로 적용됩니다.
- **용도(팩)**: 교통량 계수 / 구역 감시(사람) / 홍수 감시. 모델 파일이 없는 팩은 "사용 불가"로 표시되어 고를 수 없습니다.
- **전처리**: 기본은 **색·대비 자동 보정 (화이트밸런스 + 콘트라스트)**. 비교용으로 CLAHE·선명화·흑백도 있습니다 (아래 측정 결과 참고).
- 모델·추적기·**신뢰도 (conf)** 문턱 등.

### 팩 — 같은 엔진, 다른 용도
`packs/<이름>/pack.yaml` 하나가 모델·감지할 클래스·분석기·경보 규칙을 정합니다. 예: 홍수 감시

```yaml
model: flood_192x320_ncnn_model   # 파인튜닝한 감지 모델만 넣으면 됨
classes: auto                     # 모델 메타데이터에서 클래스 이름 읽기
analyzer: zone_alert              # 구역 안에 몇 초 넘게 있으면 경보
alerts:
  - name: 침수 감지
    classes: [water]
    hold_s: 10        # 10초 넘게 보이면 경보
    clear_s: 30       # 30초 동안 안 보이면 해제
```

- 분석기: `line_count`(카운트 선 통과, 기본) · `zone_alert`(구역 체류 경보) · 팩 폴더에 직접 만든 `파일.py:클래스`
- 직접 학습한 모델은 `tools/export_model.py 192 320 --weights best.pt --name flood` 로 NCNN 으로 바꿔 `models/` 에 넣습니다.
- GUI 에서 팩을 고르면 카운터 이름·경보 배너·이벤트 표가 팩에 맞게 바뀝니다. 형식은 [packs/README.md](packs/README.md).

---

## 어떻게 동작하나

<p align="center"><img src="docs/images/architecture.png" width="820" alt="구조도: 입력 스레드(CCTV 수신) → 추론 스레드(전처리 → YOLO11n → ByteTrack → 팩 분석기 → SQLite) → 렌더 스레드(그리기 → JPEG) → 공유 상태 → Flask 요청 스레드 → 브라우저"></p>

일은 **세 스레드가 동시에** 나눠 합니다. **① 입력**(CCTV 조각 받기·재생) → **② 추론**(감지·추적·계수) → **③ 렌더**(디버그 화면 그리기·JPEG).
스레드 사이는 **최신 것만 남기고 버리는 대기열**로 이어져 있어서, 화면 그리기나 CCTV 수신이 느려져도 계수는 밀리지 않습니다.
결과는 공유 상태(state)를 거쳐 브라우저 연결마다 도는 Flask 요청 스레드가 내보냅니다.

CPU 하나로 "놓치지 않고, 두 번 세지 않는" 계수를 하기 위해 고른 방법들입니다.

- **작은 입력 192×320**: 16:9 영상을 정사각형에 넣을 때 생기는 위아래 여백만 잘라, 차가 보이는 크기는 그대로 두고 계산을 약 40 % 줄였습니다.
- **구역 주변만 잘라서 추론 (적응형)**: 감지 구역(+여백)만 잘라 넣으면 같은 입력에 차가 더 크게 들어갑니다.
  실시간 CCTV(720×480)에서 344×208 만 잘라 구역 안 해상도가 약 2.1배가 됐습니다. 구역이 화면 대부분인 `sample.mp4` 에는 효과가 없습니다.
- **원본 4장 중 1장만 추론**: 30fps 영상을 2장에 1장 읽고(15 fps), 그중 2장에 1번만 YOLO 를 돌립니다. 사이 프레임은 트랙의 움직임으로 박스만 옮깁니다(약 0.5 ms).
  속도는 프레임 번호가 아닌 실제 시각으로 계산해서 건너뛰어도 틀어지지 않습니다.
- **원래 감지 박스 사용**: ByteTrack 의 칼만 박스는 가감속 때 실제 차보다 늦거나 앞섭니다. 추적기를 고쳐 원래 감지 박스를 보관하고,
  바닥 위치는 그대로, 크기만 1€ 필터로 떨림을 줄였습니다. 통과 시각·속도가 영상과 맞게 됐습니다.
- **도로 좌표(미터)로 판정**: 호모그래피로 화면 좌표를 도로 위 미터로 바꾼 뒤 카운트·방향·속도를 판정합니다.
  원근 때문에 먼 곳에서 한 대가 선을 두 번 넘나드는 것처럼 보이는 문제를 물리적인 최소 이동 거리로 걸러냅니다.
- **차종·색은 트랙 단위 투표**: 프레임마다 car/truck 이 바뀌는 흔들림을 트랙 전체 투표로 안정화합니다.
  어둡거나 흑백인 화면에서는 전조등·가로등 색에 좌우되므로 색을 판단하지 않습니다.
- **오래 켜 두는 장비용 처리**: 설정은 임시 파일에 쓴 뒤 교체(원자적 저장)하고 깨지면 `.bak` 으로 복구,
  SQLite WAL 모드로 웹 조회와 기록이 서로 막지 않음, 60초 넘게 프레임이 멈추면 감지·로그.

### 전처리는 측정으로 골랐습니다
CLAHE·선명화는 눈으로는 좋아 보였지만 측정해 보니 오히려 나빴습니다.

| 전처리 | 전체 F1 | 주간 | 야간 | 생성된 트랙 수 (적을수록 끊김 적음) |
|---|---|---|---|---|
| 없음 | 96.6 % | 98.4 % | 92.9 % | 71 |
| **화이트밸런스 + 대비** (기본값) | **96.6 %** | **98.4 %** | **92.9 %** | **68** |
| CLAHE + 선명화 | 89.4 % | 91.2 % | 85.7 % | 86 |

화이트밸런스(shades-of-gray)와 대비(1–99 백분위 늘이기)는 히스토그램으로 계산해 LUT 한 번으로 적용하고(1–2 ms),
어두운 장면을 억지로 밝히지 않도록 어두운 쪽을 고정했습니다. 정확도는 그대로이면서 트랙이 덜 끊겨 기본값으로 정했습니다.
필터별 파라미터와 다른 최적화의 전후 측정값은 [docs/OPTIMIZATION.md](docs/OPTIMIZATION.md) 에 정리했습니다.

### 정확도 평가
```bash
.venv/bin/python tools/eval_counts.py sample.mp4 --out results/sample_events.csv --line-m 15 --conf 0.3
python3 tools/compare_gt.py results/sample_gt.csv results/sample_events.csv
```
- `eval_counts.py` 는 서버와 **같은 파이프라인 코드**로 영상을 끝까지 돌려 통과 이벤트 CSV 를 만듭니다.
- `compare_gt.py` 가 정답(`results/sample_gt.csv`)과 시각·방향으로 맞춰 F1 을 계산합니다.
  정답은 YOLO 와 무관하게, 움직임 감지로 후보 구간 51개를 뽑고 프레임을 보며 판정해 만들었습니다 (만든 과정과 한계는 [OPTIMIZATION.md](docs/OPTIMIZATION.md#정답ground-truth을-만든-방법과-한계)).
- 설정을 바꿀 때마다 이 숫자로 확인했고, 구조를 크게 바꾼 리팩터링 전후 결과가 **바이트 단위로 같은지**도 이걸로 확인했습니다.
- 정답의 시각은 차가 **카운트 선**을 지나는 영상 시각입니다. 선 위치를 바꾸면 정답과 어긋나 F1 이 낮게 나옵니다.
- 평가용 영상(`sample.mp4`)은 촬영 장소·개인정보 때문에 저장소에 없습니다.

---

## 보안·개인정보
- 인증키(`its_key.txt`)·장치 설정(`gui_config.json`)·DB·로그·영상·모델은 저장소에 올리지 않습니다 (`.gitignore`).
- `.githooks/pre-commit` 이 커밋마다 검사해 막습니다: 커밋 작성자가 GitHub noreply 주소인지, 인증키 값(이미지 같은 바이너리 안까지)·개인키·
  URL 에 박힌 키·이메일·내부망 IP·5MB 넘는 파일. 저장소를 받은 뒤 `git config core.hooksPath .githooks` 로 한 번 켭니다.
- 인증키가 들어간 CCTV 영상 주소는 서버 안에서만 쓰고, 브라우저에는 `cctv:` 로 시작하는 이름만 보냅니다.
- 문서 이미지는 번호판을 가렸고, 사람이 멀리 있는 장면만 사용했습니다.

## 알려진 제한
- **정확도 수치는 한 영상 기준**입니다. 설정을 고른 영상과 평가한 영상이 같아서, 처음 보는 장소에서는 더 낮을 수 있습니다.
- **야간**(전조등만 보이는 구간)은 F1 92.9 % 로 주간보다 낮습니다. 야간 영상으로 파인튜닝하는 게 다음 단계입니다.
- **메모리가 실행 시간에 따라 늘어납니다** (1시간 45분에 약 0.6 → 1.0 GB). 원인을 조사 중이고, 아직 24시간 이상 연속 운영 기록은 없습니다.
- 카운트 선 위에 **걸쳐 서는 차**(주차·끼어들기)는 방향을 정하기 애매해, 정답을 만들 때도 채점에서 뺀 경우가 있습니다.
- **감지(detect) 모델만** 지원합니다. 세그멘테이션·포즈 모델은 팩 형식을 넓혀야 합니다.
- 물체 위치는 박스의 **바닥 가운데 한 점**으로 봅니다. 화면 가장자리에서 잘린 차는 위치가 덜 정확합니다.
- 보정은 도로가 **평평하다**고 가정합니다. 언덕·굽은 길은 보정 사각형 근처에서만 거리가 맞습니다.
- 카메라 **한 대** 기준입니다. 여러 대를 한 장치에서 돌리려면 추론 순서를 나눠야 합니다.
- **USB 카메라**는 GUI 목록에 나오지 않습니다. `/api/config` 의 `source` 를 카메라 번호(`"0"`)로 넣어 씁니다.
- 실시간 CCTV 는 국가교통정보센터가 제공하는 곳(고속도로·국도)만 됩니다. 영상이 끊기면 다시 연결하지만,
  월 호출 한도를 넘으면 한도가 풀릴 때까지 연결하지 않습니다.
- 라즈베리파이가 뜨거워져 **스로틀**이 걸리면 감지 횟수가 줄어듭니다. 방열판·팬을 권장합니다 (화면의 **라즈베리파이** 칸에 온도·스로틀 표시).

---

## 직접 개발

```
app.py              실행 진입점 (Flask 서버 시작)
engine/             영상 → 물체 위치 ("무엇을 세는지"는 모름)
  pipeline.py         감지 + 추적 + 사이 프레임 예측 → 팩이 정한 분석기로 전달
  packs.py            팩(pack.yaml) 읽기
  preprocess.py       화이트밸런스·대비 등 전처리
  its_cctv.py         국가교통정보센터 CCTV (캐시·백오프)
  render.py           디버그 화면 그리기
core/               세는 규칙
  analyzer.py         카운트 선 통과, 속도, 방향, 차종 투표, 주행·정차·주차   (분석기 line_count)
  zone_alert.py       구역 체류 경보                                         (분석기 zone_alert)
  autocalib.py        차선·도로 폭 자동 보정
storage/            설정(원자적 저장) · 누적 카운트 DB
runtime/            처리 스레드, 멈춤 감시, 시스템 상태
web/                Flask API, 화면 (static/index.html)
packs/              용도 모듈 (traffic · person_zone · flood)
tools/              모델 변환, 평가, 정답 비교
```

- 의존 방향은 한쪽으로만: `web`·`runtime` → `core`·`engine`·`storage`.
- 폴더별 자세한 설명·이름 규칙은 [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).
