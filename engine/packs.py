"""용도 모듈(팩): '무엇을 감지해서 어떻게 판단할지'를 packs/<이름>/pack.yaml 하나로 묶는다.

베이스(영상 입력·추론·추적·화면·저장·웹)는 그대로 두고 팩만 바꾸면 다른 용도로 동작한다.
  - model     : models/ 안의 NCNN 모델 폴더 (파인튜닝한 모델도 tools/export_model.py 로 변환해 넣으면 됨)
  - classes   : 쓸 클래스. {번호: 키} / [이름, …](모델 이름에서 찾음) / auto(모델이 아는 전부)
  - labels    : 화면에 보일 이름 {키: 한글}
  - analyzer  : line_count(카운트 선 통과, 교통) / zone_alert(구역 진입·경보) / 파일명.py:클래스명(팩 폴더 안 직접 만든 분석기)
  - counters  : 화면 카운트 칸 {이벤트 종류: 이름}
  - alerts    : zone_alert 경보 규칙 목록 (core/zone_alert.py 참고)
서버를 다시 켜지 않아도 GUI 에서 팩을 고르면 모델·분석기를 바꿔서 바로 이어서 돈다.
"""
import glob
import importlib
import importlib.util
import os
import yaml
from engine.models import list_models, model_names
from paths import BASE

PACKS = os.path.join(BASE, "packs")

# 베이스에 들어 있는 분석기
ANALYZERS = {
    "line_count": ("core.analyzer", "Analyzer"),
    "zone_alert": ("core.zone_alert", "ZoneAlertAnalyzer"),
}
DEFAULT_COUNTERS = {
    "line_count": {"approach": "순방향 (다가옴)", "away": "역방향 (멀어짐)"},
    "zone_alert": {"enter": "구역 진입", "alert": "경보 발생"},
}


class PackError(ValueError):
    pass


class Pack:
    def __init__(self, name, spec, path):
        if not isinstance(spec, dict):
            raise PackError(f"{name}: pack.yaml 이 올바르지 않아요")
        self.name, self.dir = name, os.path.dirname(path)
        self.mtime = os.path.getmtime(path)
        self.title = str(spec.get("title", name))
        self.description = str(spec.get("description", ""))
        self.model = spec.get("model")
        self.analyzer = str(spec.get("analyzer", "line_count"))
        self.classes = spec.get("classes", "auto")
        self.labels = {str(k): str(v) for k, v in (spec.get("labels") or {}).items()}
        self.counters = {str(k): str(v) for k, v in (spec.get("counters") or DEFAULT_COUNTERS.get(self.analyzer, {})).items()}
        self.alerts = list(spec.get("alerts") or [])
        self.agnostic_nms = bool(spec.get("agnostic_nms", True))  # 같은 물체가 두 클래스로 이중 검출되는 것 방지
        self.scoring = bool(spec.get("scoring", False))           # 정답 파일(*_gt.csv)로 F1 채점 (교통 카운트만)
        self.options = dict(spec.get("options") or {})              # 분석기에 넘기는 추가 설정

    # ---- 클래스 ----
    def names_for(self, model_path):
        """{모델 클래스 번호: 키}. 이 번호들만 추론 결과로 받음."""
        known = model_names(model_path)
        c = self.classes
        if c in (None, "auto", "all"):
            return dict(known)
        if isinstance(c, dict):
            return {int(k): str(v) for k, v in c.items()}
        if isinstance(c, list):
            by_name = {v: k for k, v in known.items()}
            missing = [n for n in c if n not in by_name]
            if missing:
                raise PackError(f"모델 {model_path} 에 없는 클래스: {', '.join(map(str, missing))} (모델 클래스: {', '.join(known.values())})")
            return {by_name[n]: n for n in c}
        raise PackError("classes 는 auto, 목록, {번호: 이름} 중 하나여야 해요")

    def class_filter(self, model_path):
        """모델에 넘길 classes 인자 (전부 쓰면 None)."""
        return None if self.classes in (None, "auto", "all") else sorted(self.names_for(model_path))

    # ---- 분석기 ----
    def analyzer_class(self):
        if self.analyzer in ANALYZERS:
            mod, cls = ANALYZERS[self.analyzer]
            return getattr(importlib.import_module(mod), cls)
        if ":" in self.analyzer:  # 팩 폴더 안 직접 만든 분석기: "analyzer.py:FloodAnalyzer"
            fname, cls = self.analyzer.split(":", 1)
            path = os.path.join(self.dir, fname)
            if not os.path.isfile(path) or os.path.dirname(os.path.abspath(path)) != os.path.abspath(self.dir):
                raise PackError(f"분석기 파일이 없어요: {path}")
            spec = importlib.util.spec_from_file_location(f"packs_{self.name}_{os.path.splitext(fname)[0]}", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return getattr(mod, cls)
        raise PackError(f"분석기 종류를 모르겠어요: {self.analyzer} (가능: {', '.join(ANALYZERS)}, 또는 파일.py:클래스)")

    def make_analyzer(self, cfg, names):
        return self.analyzer_class()(cfg, names=names, pack=self)

    # ---- 점검 ----
    def problems(self, model=None):
        """이 팩을 model(기본: 팩의 모델)로 돌릴 때의 문제 (없으면 빈 목록). GUI 목록·저장 전 확인에 씀."""
        out = []
        model = model or self.model
        models = [m["path"] for m in list_models()]
        if not model:
            out.append("model 이 비어 있어요")
        elif model not in models:
            out.append(f"모델 없음: models/{model} (tools/export_model.py 로 만들어 넣으세요)")
        else:
            try:
                names = self.names_for(model)
                keys = set(names.values())
                for r in self.alerts:
                    bad = [c for c in (r.get("classes") or []) if c not in keys]
                    if bad:
                        out.append(f"경보 '{r.get('name')}' 의 클래스가 모델에 없음: {', '.join(bad)}")
            except PackError as e:
                out.append(str(e))
        try:
            self.analyzer_class()
        except Exception as e:  # noqa: BLE001
            out.append(f"분석기 오류: {e}")
        return out

    def ui(self):
        """브라우저에 보낼 정보."""
        return {"name": self.name, "title": self.title, "kind": self.analyzer, "counters": self.counters,
                "labels": self.labels, "scoring": self.scoring}


def pack_path(name):
    if not name or "/" in name or "\\" in name or name.startswith("."):
        raise PackError(f"팩 이름이 올바르지 않아요: {name!r}")
    return os.path.join(PACKS, name, "pack.yaml")


def load_pack(name):
    path = pack_path(name)
    if not os.path.isfile(path):
        raise PackError(f"팩이 없어요: packs/{name}/pack.yaml")
    with open(path, encoding="utf-8") as f:
        return Pack(name, yaml.safe_load(f), path)


def pack_mtime(name):
    try:
        return os.path.getmtime(pack_path(name))
    except (OSError, PackError):
        return None


def list_packs():
    out = []
    for p in sorted(glob.glob(os.path.join(PACKS, "*", "pack.yaml"))):
        name = os.path.basename(os.path.dirname(p))
        try:
            pk = load_pack(name)
            probs = pk.problems()
            out.append({**pk.ui(), "description": pk.description, "model": pk.model, "ready": not probs, "problems": probs})
        except Exception as e:  # noqa: BLE001  (깨진 pack.yaml 하나가 목록 전체를 막지 않게)
            out.append({"name": name, "title": name, "ready": False, "problems": [f"pack.yaml 오류: {e}"]})
    return out
