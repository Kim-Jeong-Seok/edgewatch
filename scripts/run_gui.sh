#!/bin/bash
# 서버 실행 (systemd 서비스 traffic-gui 가 이 스크립트를 씀). 실행할 때마다 logs/ 에 새 로그 파일, gui.log 는 최신 것을 가리킴.
cd "$(dirname "$0")/.." || exit 1
mkdir -p logs
ls -1t logs/gui_*.log 2>/dev/null | tail -n +21 | xargs -r rm --
LOG="logs/gui_$(date +%Y%m%d_%H%M%S).log"
ln -sfn "$LOG" gui.log
exec .venv/bin/python -u app.py >> "$LOG" 2>&1
