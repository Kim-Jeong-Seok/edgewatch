"""서버 전체에서 하나씩 쓰는 공유 객체. 웹·처리·감시 스레드가 모두 여기 것을 씀."""
from engine.render import Renderer
from runtime.autocal_buffer import AutoCalBuffer
from runtime.health import Health
from runtime.state import State
from runtime.sysmon import SysMon
from storage.count_store import CountStore, COUNTS_DB

state = State()
store = CountStore(COUNTS_DB)
autocal_buf = AutoCalBuffer()
sysmon = SysMon()
health = Health()
renderer = Renderer(state.publish_jpg)  # 디버그·원본 스트림 그리기 전용 스레드
