@echo off
rem Stop the RAG Agent demo container (keeps the image and index data).
setlocal
set "NAME=rag-agent"
docker stop %NAME%
if errorlevel 1 (
  echo [!] %NAME% is not running.
  exit /b 0
)
echo stopped: %NAME%
