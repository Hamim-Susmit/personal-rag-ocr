@echo off
cd /d "%~dp0personal-rag" || exit /b 1
docker compose -f compose.local.yml down
pause
