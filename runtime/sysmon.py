"""시스템 모니터: CPU·메모리·온도·스로틀 (1초 간격)."""
import os
import subprocess
import threading
import time
import psutil


# ---------------- 시스템 모니터 (1초 간격) ----------------
THROTTLE_BITS = {0: "저전압", 1: "클럭 제한", 2: "스로틀링", 3: "온도 한계"}


def read_throttled():
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=1).stdout
        return int(out.strip().split("=")[1], 16)
    except Exception:
        return None


def read_temp():
    try:
        with open("/sys/class/thermal/thermal_zone0/temp") as f:
            return int(f.read()) / 1000
    except OSError:
        return None


def read_freq_mhz():
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq") as f:
            return int(f.read()) // 1000
    except OSError:
        return None


class SysMon(threading.Thread):
    """요청 수와 무관하게 1초마다 한 번만 측정해서 저장 (cpu_percent 는 호출 간격 기준이라)."""

    def __init__(self):
        super().__init__(daemon=True)
        self.data = {}
        self.proc = psutil.Process()

    def run(self):
        psutil.cpu_percent(percpu=True)
        self.proc.cpu_percent()
        while True:
            time.sleep(1.0)
            try:
                self._measure()
            except Exception as e:  # noqa: BLE001  측정 한 번 실패로 스레드가 죽지 않게
                print("시스템 측정 오류:", e, flush=True)

    def _measure(self):
        cores = psutil.cpu_percent(percpu=True)
        vm, sw = psutil.virtual_memory(), psutil.swap_memory()
        thr = read_throttled()
        self.data = {
            "cpu": round(sum(cores) / len(cores), 1),
            "cores": [round(c) for c in cores],
            "proc_cpu": round(self.proc.cpu_percent() / len(cores), 1),  # 이 프로그램 몫 (전체 대비 %)
            "mem_used": round((vm.total - vm.available) / 2**20),
            "mem_total": round(vm.total / 2**20),
            "mem_pct": vm.percent,
            "proc_mem": round(self.proc.memory_info().rss / 2**20),
            "swap_used": round(sw.used / 2**20),
            "temp": read_temp(),
            "freq": read_freq_mhz(),
            "load": [round(x, 2) for x in os.getloadavg()],
            "throttled_now": [n for b, n in THROTTLE_BITS.items() if thr is not None and thr >> b & 1],
            "throttled_past": [n for b, n in THROTTLE_BITS.items() if thr is not None and thr >> (b + 16) & 1],
            "time": time.strftime("%H:%M:%S"),
        }
