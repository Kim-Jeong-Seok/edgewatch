# 용도 모듈 (팩)

베이스 프로그램(영상 입력 → 추론 → 추적 → 화면·저장·웹)은 그대로 두고, **팩 폴더 하나만 바꿔 끼우면** 다른 용도로 동작해요.
GUI 설정의 **추론 → 용도 모듈 (팩)** 에서 고르면 서버를 다시 켜지 않아도 그 팩의 모델과 분석기로 바뀌어요.

```
packs/
  traffic/pack.yaml      교통량 계수 (기본)          — 카운트 선 통과, 속도·차종·색·정차
  person_zone/pack.yaml  구역 감시 (사람)  — 예시     — 같은 기본 모델, '사람'만 받아 구역 경보
  flood/pack.yaml        홍수 감시          — 틀       — 파인튜닝한 홍수 모델을 넣으면 동작
```

## 새 모델(예: 홍수)을 넣는 순서

1. 홍수 데이터로 YOLO 를 파인튜닝해서 `best.pt` 를 만들어요. 감지(detect) 모델이어야 해요.
   예를 들어 클래스는 `water`, `flooded_car`, `person` 이에요.
2. 파이에서 NCNN 으로 변환해요.
   ```bash
   .venv/bin/python tools/export_model.py 192 320 --weights best.pt --name flood
   ```
   그러면 `models/flood_192x320_ncnn_model/` 이 생겨요. 클래스 이름도 모델 안에 같이 저장돼요.
3. `packs/flood/pack.yaml` 의 `model` 과 `alerts` 의 클래스 이름을 내 모델에 맞춰요.
4. GUI 에서 **홍수 감시** 를 고르고 적용·저장하면 끝이에요.
   모델이 아직 없으면 목록에 "사용 불가"로 보이고 이유가 나와요.

## pack.yaml 항목

| 항목 | 뜻 |
|---|---|
| `title`, `description` | GUI 에 보일 이름·설명 |
| `model` | `models/` 안의 NCNN 모델 폴더 이름 |
| `classes` | 받을 클래스. `auto`(모델이 아는 전부), `[이름, …]`(모델 이름으로 고름), `{번호: 키}` 중 하나 |
| `labels` | 화면에 보일 한글 이름 `{키: 이름}` |
| `analyzer` | `line_count`(카운트 선 통과 — 교통), `zone_alert`(구역 진입·경보), `파일.py:클래스`(팩 폴더 안 직접 만든 분석기) |
| `counters` | 카운트 칸 2개의 이름 `{이벤트 종류: 이름}` |
| `alerts` | `zone_alert` 경보 규칙 목록 (아래) |
| `agnostic_nms` | `true` 면 겹친 박스는 클래스가 달라도 하나만 남김. 물 위의 사람처럼 겹치는 게 정상이면 `false` |
| `scoring` | 정답 파일(`results/<영상>_gt.csv`)로 F1 채점 (교통 카운트만) |

경보 규칙 하나:

```yaml
- name: 침수 감지      # 화면·기록에 보일 이름
  classes: [water]     # 어떤 클래스 (비우면 전부)
  min_count: 1         # 구역 안에 동시에 몇 개 이상이면
  hold_s: 10           # 그 상태가 몇 초 넘게 이어지면 경보 시작
  clear_s: 30          # 조건이 풀린 뒤 몇 초 지나면 해제
```

경보가 시작되면 화면 카운트 칸 아래에 빨간 띠가 뜨고, 해당 물체는 빨간 박스로 보여요.
기록은 누적 저장소(`data/counts.db`)에 남아요. 해제되면 지속 시간도 같이 저장돼요.
교통 이외 팩의 카운트는 `팩이름:소스` 로 따로 쌓여서 교통 카운트와 섞이지 않아요.

## 직접 만든 분석기

판단 방식 자체가 다르면 팩 폴더에 분석기 파일을 넣고 `analyzer: analyzer.py:MyAnalyzer` 로 가리키면 돼요.
`core/zone_alert.py` 를 복사해서 고치는 게 가장 쉬워요. 분석기가 지켜야 하는 것은 다음과 같아요.

- `__init__(cfg, names, pack)`
- `update(det, t, frame_shape, rect)` 와 `peek(det)` — 물체별 표시 정보 목록을 돌려줘요
- `vote_colors(frame, det)`, `reset()`, `set_geometry(cfg)`, `geometry()`
- 속성 `sink`, `all_events`, `t_first`, `color_off`, `geom_ver`, `zone_poly`
- 선택: `alert_status(t)`

`core.analyzer.Analyzer` 를 상속하면 보정·구역 기하는 그대로 물려받아요.

## 한계

- 감지(detect) 모델만 돼요. 물 영역을 픽셀 단위로 나누는 분할(segment) 모델은 아직 안 돼요.
  그런 모델은 분석기와 추론 단계를 조금 더 손봐야 해요.
- 박스 바닥 가운데 점이 구역 안인지로 판단해요. 넓게 퍼진 물 박스는 구역을 넉넉히 잡는 게 좋아요.
