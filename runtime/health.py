"""처리 상태 기록과 로그 함수."""
import time


def log(*a):
    """시각을 붙여 로그 파일(표준 출력)에 남김."""
    print(time.strftime("[%m-%d %H:%M:%S]"), *a, flush=True)


class Health:
    """처리 스레드가 살아서 일하는지 기록 — 감시 스레드와 상태 로그가 봄."""
    def __init__(self):
        self.last_frame = time.time()   # 마지막으로 프레임을 처리한 시각
        self.frames = 0                 # 서버 시작 후 처리한 프레임 수
        self.errors = 0                 # 처리 스레드가 오류로 다시 시작한 횟수
        self.idle_reason = None         # 일부러 쉬는 중이면 이유 (일시정지 등) — 감시 대상 아님
        self.source = None
