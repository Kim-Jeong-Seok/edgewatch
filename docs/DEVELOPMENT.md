# 개발 문서

메인 소개는 [README](../README.md) 에 있습니다. 여기는 구조·규칙·설치·평가 같은 개발용 내용입니다.

## 폴더 구조

```
app.py              실행 진입점 (서버 시작)
paths.py            프로젝트 경로 (BASE, models/)

engine/             기술 엔진 — 영상 → 차 위치. "무엇을 세는지"는 모름
  pipeline.py         YOLO 감지 + ByteTrack 추적(+사이 프레임 예측) → 팩이 정한 분석기로 전달
  packs.py            용도 모듈(팩) 읽기 — 모델·클래스·분석기·경보 규칙 묶음
  tracker_patch.py    ByteTrack 보정 (원래 검출 박스 보관)
  models.py           모델·추적기 목록, NCNN 스레드 설정
  sources.py          영상 파일·USB 카메라·CCTV 열기
  its_cctv.py         국가교통정보센터 실시간 CCTV
  render.py           디버그 화면 그리기, 렌더 스레드
  filters.py          1€ 필터
  preprocess.py       추론 전처리 (화이트밸런스, 콘트라스트, CLAHE, 선명화) — 설정 infer_filter

core/               비즈니스 로직 — 차를 세는 규칙
  analyzer.py         카운트 선 통과, 속도, 구역, 방향, 차종 투표, 상태(주행·정차·주차)  — 분석기 line_count
  zone_alert.py       구역 진입·경보 (물체가 구역에 몇 초 넘게 있으면 경보)            — 분석기 zone_alert
  vehicles.py         차종 정의
  vehicle_color.py    차 색 판정
  autocalib.py        자동 보정 (차선·도로 폭)
  scoring.py          정답과 비교해 F1 채점

storage/            저장
  config.py           설정 파일 (원자적 저장, .bak 복구, 영상별 보정 프로필)
  count_store.py      누적 카운트 DB (data/counts.db)

runtime/            실행 관리 — 스레드와 공유 객체
  context.py          서버 전체 공유 객체 (state, store, health …)
  worker.py           처리 스레드 (소스 열기 → 프레임 처리 → 결과 반영, 오류 시 재시작)
  state.py            웹·처리 스레드 공유 상태
  watchdog.py         멈춤 감시, 5분마다 상태 로그
  health.py           처리 상태 기록, log()
  sysmon.py           CPU·메모리·온도·스로틀
  autocal_buffer.py   자동 보정 재료 수집

web/                웹
  server.py           Flask API·스트림
  static/             화면 (index.html, camera.js)

packs/              용도 모듈 — 팩 하나 = pack.yaml (+ 직접 만든 분석기). 자세한 건 packs/README.md
  traffic/            교통량 계수 (기본)
  person_zone/        구역 감시 (사람) — 같은 모델로 용도만 바꾼 예시
  flood/              홍수 감시 틀 — 파인튜닝한 모델을 넣으면 동작
tools/              개발 도구 (직접 실행)
scripts/            셸 스크립트 (run_gui.sh — systemd 서비스가 씀)
trackers/           추적기 설정 (yaml)
models/             감지 모델 (NCNN 폴더, .pt)
data/  results/  logs/  backup/  archive/   데이터·평가 결과·로그·백업·옛 시험 코드
                    (저장소에는 results/*_gt.csv 와 archive/ 만 올라감)
```

**의존 방향**: `web`·`runtime` → `core`·`engine`·`storage`. `core`·`engine`·`storage` 는 `web`·`runtime` 을 모릅니다.
(예외: `engine/pipeline.py` 가 팩(`engine/packs.py`)이 정한 분석기(`core/…`)를 만들어 프레임마다 넘겨 줌)

## 이름 규칙

| 대상 | 규칙 | 예 |
|---|---|---|
| 폴더 | 역할(계층) 이름 | `engine/`, `core/`, `storage/` |
| 모듈 파일 | 다루는 대상, 소문자 명사 `snake_case` | `pipeline.py`, `count_store.py` |
| 실행 진입점 | 루트에 `app.py` 하나 | |
| 도구 (`tools/`) | `동사_대상.py` | `eval_counts.py`, `compare_gt.py`, `export_model.py` |
| 셸 스크립트 (`scripts/`) | `동사_대상.sh` | `run_gui.sh` |
| 모델 폴더 | `yolo11n_<높이>x<너비>_ncnn_model` | `yolo11n_192x320_ncnn_model` |
| 정답 / 평가 결과 | `results/<영상>_gt.csv` / `results/<영상>_events_<설명>.csv` | `sample_gt.csv` |
| 백업 | `backup/<원래 이름>.before_<작업>.<확장자>` | `count_gui.before_persist.py` |

## 설치

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python tools/export_model.py     # 모델 다운로드(처음 한 번) + 변환 → models/yolo11n_192x320_ncnn_model/
git config core.hooksPath .githooks        # 커밋 전 비밀·개인정보 검사 켜기 (저장소를 받은 뒤 한 번)
```

국가교통정보센터 CCTV 를 쓰려면 [오픈API](https://www.its.go.kr/opendata/)에서 인증키를 직접 발급받아
`its_key.txt` 에 한 줄로 넣습니다 (`chmod 600 its_key.txt`). 키는 서버 안에서만 쓰고 브라우저·로그로 내보내지 않습니다.

## 저장소에 올리지 않는 것

`.gitignore` 로 막고, `.githooks/pre-commit` 이 커밋할 때마다 한 번 더 검사합니다.

| 대상 | 이유 |
|---|---|
| `its_key.txt` | 인증키 |
| `gui_config.json` | 장치별 설정 (CCTV 이름·보정값). 없으면 기본값으로 시작 |
| `data/`, `logs/` | 누적 카운트 DB, 로그 |
| `models/`, 영상, 이미지 | 용량·저작권·촬영 장소. 모델은 `tools/export_model.py` 로 다시 만듦 |

검사 항목:
- 커밋 작성자 이메일이 GitHub noreply 주소인지
- 인증키 값, 개인키, URL 에 박힌 키, 이메일 주소, 내부망 IP
- 5 MB 넘는 파일

## 실행

```bash
systemctl --user restart traffic-gui      # 서비스 (자동 시작·재시작)
.venv/bin/python app.py                   # 직접 실행 (서비스를 멈춘 뒤)
```

## 평가

```bash
.venv/bin/python tools/eval_counts.py sample.mp4 --out results/sample_events.csv [--line-m 15] [--conf 0.3] [--filter wb,contrast] [--model ...]
python3 tools/compare_gt.py results/sample_gt.csv results/sample_events.csv
```

정답의 시각 `t` 는 차가 **카운트 선**을 지나는 영상 시각입니다. 선 위치를 바꾸면 정답과 어긋나 F1 이 낮게 나옵니다.
`sample_gt.csv` 는 지금 설정의 15 m 선 기준입니다. 예전 1.8 m 선 기준 정답(`sample_gt_line1.8m.csv`)은 저장소에 없습니다.
