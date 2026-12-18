@echo off
setlocal
cd /d "%~dp0personal-rag" || exit /b 1
docker info >nul 2>&1 || (echo Install and start Docker Desktop first. & pause & exit /b 1)
docker compose -f compose.local.yml up --build --wait || (pause & exit /b 1)
start "" "http://127.0.0.1:8501"
choice /M "Download llama3 for local chat (several GB, optional)"
if errorlevel 2 exit /b 0
docker compose -f compose.local.yml exec -T ollama ollama pull llama3
pause
