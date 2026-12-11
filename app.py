"""도로 차량 카운터 — 실행 진입점.

실행:  .venv/bin/python app.py      (서비스는 scripts/run_gui.sh)
접속:  http://<라즈베리파이 IP>:8000

구조:
  engine/   기술 엔진 — 영상 열기, YOLO 감지, ByteTrack 추적, 화면 그리기
  core/     비즈니스 로직 — 차를 세는 규칙(카운트·속도·구역·차종·색), 자동 보정, 채점
  storage/  저장 — 설정 파일, 누적 카운트 DB
  runtime/  실행 관리 — 처리 스레드, 공유 상태, 감시, 시스템 모니터
  web/      웹 서버와 화면
"""
import faulthandler
import logging
import os
import signal
import threading

from runtime.context import renderer, sysmon
from runtime.health import log
from runtime.watchdog import watchdog
from runtime.worker import worker
from web.server import app

if __name__ == "__main__":
    faulthandler.enable()  # 추론·영상 라이브러리(C 코드)에서 죽어도 마지막 위치가 로그에 남게
    faulthandler.register(signal.SIGUSR1, all_threads=True)  # kill -USR1 <pid> → 모든 스레드 상태를 로그에
    logging.getLogger("werkzeug").setLevel(logging.WARNING)  # 매초 오는 /api/stats 요청 기록은 빼서 로그가 안 커지게
    log(f"서버 시작 (pid {os.getpid()})")
    renderer.start()
    threading.Thread(target=worker, daemon=True, name="worker").start()
    threading.Thread(target=watchdog, daemon=True, name="watchdog").start()
    sysmon.start()
    app.run(host="0.0.0.0", port=8000, threaded=True)
