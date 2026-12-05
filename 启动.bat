@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

rem 以脚本所在目录为工作目录（双击时当前目录未必是这里）
cd /d "%~dp0"

echo ============================================================
echo   紫悦 RAG 智能体  ·  一键启动
echo ============================================================
echo.

rem ---- 1. 选择 Python：优先 D:\Miniconda3\python.exe，否则用 PATH 里的 python ----
set "PY="
if exist "D:\Miniconda3\python.exe" (
    set "PY=D:\Miniconda3\python.exe"
) else (
    where python >nul 2>nul
    if not errorlevel 1 set "PY=python"
)
if not defined PY (
    echo [FAIL] 未找到 Python。请安装 Python 3.9+ 或将其加入 PATH。
    echo        推荐安装到 D:\Miniconda3\，然后重试本脚本。
    pause
    exit /b 1
)
echo [OK] 使用解释器：!PY!
echo.

rem ---- 2~4. 依赖 / .env 三个键 / knowledge 索引：交给 check_env.py 汇总 ----
"!PY!" "%~dp0check_env.py"
if errorlevel 1 (
    echo.
    echo [FAIL] 环境自检未通过，启动已中止。请按上方提示修复后重试。
    pause
    exit /b 1
)

rem ---- 5. 启动 Streamlit ----
echo.
echo [启动] 正在启动 Streamlit，浏览器稍后会自动打开...
echo        本地地址：http://localhost:8501  ^(若被占用会自动换到 8502 等^)
echo        关闭本窗口或按 Ctrl+C 可停止服务。
echo.
"!PY!" -m streamlit run "%~dp0app.py"

echo.
echo [退出] Streamlit 已停止。
pause
