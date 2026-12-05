# -*- coding: utf-8 -*-
"""环境自检脚本（供 启动.bat 调用，也可单独运行：python check_env.py）。

只检查、不修改；不打印任何密钥值，仅判断键是否存在。
退出码：0 = 可以启动；1 = 存在阻断问题（缺依赖 / 缺 .env / 缺主程序）。
"""
import os
import sys
from pathlib import Path

# 强制 stdout 用 UTF-8：避免在 chcp 65001 的 cmd 窗口 / 管道中中文乱码
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# 用脚本自身位置定位项目根，不依赖当前工作目录
ROOT = Path(__file__).resolve().parent

_fail = 0


def ok(msg):
    print(f"[OK]   {msg}")


def warn(msg):
    print(f"[WARN] {msg}")


def fail(msg):
    global _fail
    _fail += 1
    print(f"[FAIL] {msg}")


print("=" * 60)
print(" 紫悦 RAG 智能体 · 环境自检")
print("=" * 60)
print(f"项目目录：{ROOT}")
print()

# ---- 1. Python 解释器 ----
_ver = sys.version.split()[0]
ok(f"Python {_ver}（{sys.executable}）")
if sys.version_info < (3, 9):
    fail("Python 版本过低，需要 3.9 及以上")

# ---- 2. 依赖包 ----
_DEPS = [
    ("streamlit", "streamlit"),
    ("openai", "openai"),
    ("dotenv", "python-dotenv"),
    ("fastembed", "fastembed"),
    ("numpy", "numpy"),
    ("openpyxl", "openpyxl"),
]
for _mod, _pkg in _DEPS:
    try:
        __import__(_mod)
        ok(f"依赖已安装：{_pkg}")
    except Exception:
        fail(f"缺少依赖：{_pkg}  →  pip install -r requirements.txt")

# ---- 3. .env 三个键（只判断键存在，绝不打印值）----
_env = ROOT / ".env"
_NEED = ["DEEPSEEK_API_KEY", "DEEPSEEK_BASE_URL", "DEEPSEEK_MODEL"]
if not _env.exists():
    fail(".env 不存在 → 请在项目根目录新建 .env，填入 DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL / DEEPSEEK_MODEL")
else:
    _keys = set()
    try:
        for _line in _env.read_text(encoding="utf-8", errors="ignore").splitlines():
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _keys.add(_line.split("=", 1)[0].strip())
    except Exception:
        pass
    _missing = [k for k in _NEED if k not in _keys]
    if _missing:
        fail(f".env 缺少键：{', '.join(_missing)}（请补全；.env 已被 .gitignore 排除，勿提交）")
    else:
        ok(f".env 三个键齐全：{', '.join(_NEED)}（未打印值）")

# ---- 4. knowledge 索引 ----
_kb = ROOT / "knowledge"
if not _kb.is_dir():
    fail("knowledge/ 目录不存在")
else:
    _idxs = sorted(
        list(_kb.glob("*/content_index.pkl")) + list(_kb.glob("*.pkl"))
    )
    _idxs = [p for p in _idxs if p.name.endswith("_index.pkl")]
    if _idxs:
        _names = []
        for _p in _idxs:
            _names.append(_p.parent.name if _p.parent != _kb else _p.stem.replace("_index", ""))
        ok(f"知识库索引 {len(_idxs)} 个：{', '.join(_names)}")
    else:
        warn("未发现索引文件（首次启动会自动为已有 content.txt 建索引，可能较慢）")

# ---- 5. 嵌入模型缓存 ----
_cache = ROOT / ".fastembed_cache"
if _cache.is_dir() and next(_cache.iterdir(), None) is not None:
    ok("嵌入模型缓存已就绪（.fastembed_cache/，可离线运行）")
else:
    warn("未发现 .fastembed_cache/：首次运行会联网下载 BGE 嵌入模型；"
         "若报 WinError 10054，请先 set HF_ENDPOINT=https://hf-mirror.com（见 README）")

# ---- 6. 主程序文件 ----
for _f in ("app.py", "rag.py"):
    if (ROOT / _f).exists():
        ok(f"{_f} 存在")
    else:
        fail(f"缺少主程序文件：{_f}")

print()
print("=" * 60)
if _fail:
    print(f"自检未通过：{_fail} 个阻断问题，请按上方提示处理后重试。")
    sys.exit(1)
else:
    print("自检通过，可以启动。")
    sys.exit(0)
