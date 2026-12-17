@echo off
rem ---------------------------------------------------------------
rem  RAG Agent demo - one click start (Windows / Docker Desktop)
rem  1) ensure docker daemon is up (auto launch Docker Desktop)
rem  2) start existing container, or create it from the image
rem  3) wait for /readyz then open the console
rem  Optional env overrides: RAG_IMAGE, RAG_MODELS, DOCKER_DESKTOP
rem  Set NO_BROWSER=1 to skip opening the browser.
rem ---------------------------------------------------------------
setlocal

if not defined RAG_IMAGE    set "RAG_IMAGE=rag-agent:1.1.1"
if not defined RAG_MODELS   set "RAG_MODELS=%USERPROFILE%\.cache\huggingface"
if not defined DOCKER_DESKTOP set "DOCKER_DESKTOP=E:\Docker\DockerDesktop\Docker Desktop.exe"

set "NAME=rag-agent"
set "ROOT=%~dp0.."
set "CFG=%~dp0config.container.yaml"
set "URL=http://localhost:8000/ui/"

docker info >nul 2>&1
if not errorlevel 1 goto daemon_ok

echo [1/3] Docker daemon is not running, launching Docker Desktop ...
if exist "%DOCKER_DESKTOP%" start "" "%DOCKER_DESKTOP%"
set /a tries=0
:wait_daemon
set /a tries+=1
ping -n 3 127.0.0.1 >nul
docker info >nul 2>&1
if not errorlevel 1 goto daemon_ok
if %tries% geq 60 goto daemon_fail
goto wait_daemon

:daemon_fail
echo [x] Docker Desktop did not become ready in 180s. Start it manually, then rerun this file.
pause
exit /b 1

:daemon_ok
echo [1/3] docker daemon OK

docker inspect --format "{{.Name}}" %NAME% >nul 2>&1
if not errorlevel 1 goto start_existing

echo [2/3] creating container %NAME% from %RAG_IMAGE% ...
docker run -d --name %NAME% ^
  --env-file "%ROOT%\.env" ^
  -p 8000:8000 ^
  --dns 223.5.5.5 ^
  -v "%RAG_MODELS%:/models" ^
  -v "%CFG%:/app/config.yaml:ro" ^
  -e HF_HUB_OFFLINE=1 -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 ^
  --restart unless-stopped ^
  %RAG_IMAGE%
if errorlevel 1 goto run_fail
goto wait_ready

:start_existing
echo [2/3] starting existing container %NAME% ...
docker start %NAME% >nul
if errorlevel 1 goto run_fail

:wait_ready
echo [3/3] waiting for http://127.0.0.1:8000/readyz ...
set /a tries=0
:wait_ready_loop
set /a tries+=1
ping -n 3 127.0.0.1 >nul
curl -s -m 3 -o nul http://127.0.0.1:8000/readyz
if not errorlevel 1 goto ready_ok
if %tries% geq 45 goto ready_slow
goto wait_ready_loop

:ready_slow
echo [!] still not ready after 90s, showing container log tail:
docker logs --tail 30 %NAME%
goto open_ui

:ready_ok
echo [3/3] ready.
curl -s -m 5 http://127.0.0.1:8000/readyz
echo.

:open_ui
docker ps --filter "name=^%NAME%$" --format "container={{.Names}}  status={{.Status}}  ports={{.Ports}}"
if not defined NO_BROWSER start "" "%URL%"
echo console:    %URL%
echo metrics:    http://127.0.0.1:8000/metrics
echo api docs:   http://127.0.0.1:8000/docs
exit /b 0

:run_fail
echo [x] docker run/start failed. Full log:
docker logs --tail 40 %NAME%
pause
exit /b 1
