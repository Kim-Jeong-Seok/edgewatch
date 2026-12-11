"""멈춤 감시 + 주기적 상태 로그."""
import faulthandler
import os
import sys
import threading
import time
import psutil
from runtime.context import health
from runtime.health import log
from runtime.sysmon import read_temp, read_throttled


STALL_S = 60          # 이 시간 넘게 프레임을 하나도 처리 못 하면 '멈춤'
STALL_EXIT_S = 180    # 감독(systemd 등) 아래에서 돌 때: 이만큼 멈추면 프로세스를 끝내 다시 시작되게
HEARTBEAT_S = 300     # 상태 기록 간격


def watchdog():
    """처리 멈춤 감시 + 5분마다 상태 기록. 다음에 멈추면 원인을 로그로 볼 수 있게."""
    proc = psutil.Process()
    supervised = bool(os.environ.get("TRAFFIC_SUPERVISED"))
    last_beat, last_frames, reported = time.time(), 0, False
    while True:
        time.sleep(10)
        try:
            now = time.time()
            stalled = now - health.last_frame if health.idle_reason is None else 0.0
            if stalled > STALL_S and not reported:
                reported = True
                log(f"처리 멈춤 감지: {stalled:.0f}초째 프레임 없음 (소스 {health.source}). 모든 스레드 상태:")
                faulthandler.dump_traceback(file=sys.stdout, all_threads=True)
                sys.stdout.flush()
            if stalled <= STALL_S and reported:
                reported = False
                log("처리 다시 진행됨")
            if supervised and stalled > STALL_EXIT_S:
                log(f"{stalled:.0f}초 멈춤 → 프로세스를 끝내 감독 프로그램이 다시 시작하게 함")
                os._exit(3)
            if now - last_beat >= HEARTBEAT_S:
                vm = psutil.virtual_memory()
                fps = (health.frames - last_frames) / (now - last_beat)
                thr = read_throttled()
                alive = sorted(t.name for t in threading.enumerate())
                log(f"상태: 소스 {health.source} · 처리 {fps:.1f} fps · 누적 {health.frames} 프레임 · 오류 재시작 {health.errors}회 · "
                    f"메모리 이 프로그램 {proc.memory_info().rss / 2**20:.0f}MB / 여유 {vm.available / 2**20:.0f}MB · "
                    f"온도 {read_temp() or 0:.0f}°C · 스로틀 {hex(thr) if thr is not None else '?'} · "
                    f"{'일시정지' if health.idle_reason else '진행'} · 스레드 {len(alive)}개 {','.join(n for n in alive if not n.startswith('Thread-'))}")
                last_beat, last_frames = now, health.frames
        except Exception as e:  # noqa: BLE001
            print("감시 오류:", e, flush=True)
