# -*- coding: utf-8 -*-
"""LLM 配置模块：支持多厂商（DeepSeek/OpenAI/通义/智谱/自定义/本地），
用户可自填 base_url / api_key / model，并可选检测可用模型。

设计原则：
- 不侵入 app.py 既有逻辑；由 app.py 调用本模块获取“运行时配置”。
- 用户配置存 user_config.json（已 .gitignore），绝不进版本库、不打印密钥。
- 默认回退 .env 中的 DEEPSEEK_* 配置。
"""
import json
import os
from pathlib import Path

BASE_DIR = Path(__file__).parent
CONFIG_FILE = BASE_DIR / "user_config.json"

# 内置厂商预设（base_url 是“认家”的关键）
PROVIDERS = {
    "xai":      {"label": "Grok / xAI（默认）", "base_url": "https://api.x.ai/v1", "model": "grok-4.7"},
    "deepseek": {"label": "DeepSeek",        "base_url": "https://api.deepseek.com", "model": "deepseek-chat"},
    "openai":   {"label": "OpenAI",          "base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini"},
    "qwen":     {"label": "通义千问（兼容模式）", "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "qwen-plus"},
    "glm":      {"label": "智谱 GLM",         "base_url": "https://open.bigmodel.cn/api/paas/v4", "model": "glm-4-flash"},
    "ollama":   {"label": "本地 Ollama（离线/免费）", "base_url": "http://localhost:11434/v1", "model": "qwen2.5"},
    "custom":   {"label": "自定义（手填 base_url）", "base_url": "", "model": ""},
}

# 默认厂商（.env 未指定 DEEPSEEK_BASE_URL 时的回退，与 PROVIDERS 的默认项保持一致）
_DEFAULT_PROVIDER = "xai"
_DEFAULT_BASE_URL = PROVIDERS[_DEFAULT_PROVIDER]["base_url"]
_DEFAULT_MODEL = PROVIDERS[_DEFAULT_PROVIDER]["model"]

# 免费试用额度（元）。0 或负数表示不限制（用于开发者本人）。
FREE_QUOTA_YUAN = 0.1
# DeepSeek 计价（元/百万 token），用于估算试用花费；其他厂商仅按此近似
_PRICE_IN = 2.0
_PRICE_OUT = 8.0


def load_user_config() -> dict:
    if CONFIG_FILE.exists():
        try:
            d = json.loads(CONFIG_FILE.read_text(encoding="utf-8"))
            if isinstance(d, dict):
                return d
        except Exception:
            pass
    return {}


def save_user_config(cfg: dict):
    """写临时文件 + os.replace 原子替换，避免写入中断留下半截 JSON（bootstrap 表单保存后 rerun 依赖完整落盘）。"""
    _tmp = CONFIG_FILE.with_suffix(CONFIG_FILE.suffix + ".tmp")
    _tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(_tmp, CONFIG_FILE)


def effective_config() -> dict:
    """返回当前生效的 {base_url, api_key, model, provider, source}。
    优先级：用户配置(非空) > .env(DEEPSEEK_*)。
    """
    u = load_user_config()
    env_key = os.getenv("DEEPSEEK_API_KEY")
    if u.get("api_key"):
        return {
            "base_url": u.get("base_url") or os.getenv("DEEPSEEK_BASE_URL", _DEFAULT_BASE_URL),
            "api_key": u["api_key"],
            "model": u.get("model") or os.getenv("DEEPSEEK_MODEL", _DEFAULT_MODEL),
            "provider": u.get("provider", "custom"),
            "source": "user",
        }
    return {
        "base_url": os.getenv("DEEPSEEK_BASE_URL", _DEFAULT_BASE_URL),
        "api_key": env_key,
        "model": os.getenv("DEEPSEEK_MODEL", _DEFAULT_MODEL),
        "provider": _DEFAULT_PROVIDER,
        "source": "env",
    }


def estimate_cost(prompt_tokens: int, completion_tokens: int) -> float:
    return (prompt_tokens / 1_000_000) * _PRICE_IN + (completion_tokens / 1_000_000) * _PRICE_OUT


def quota_state() -> dict:
    """返回试用额度状态 {used, quota, remaining, exhausted, source}。

    语义（本函数是"赠送额度"的唯一判定处）：
    - source=="user"（用户自填 Key，用自己的钱）：不限额度、不计费，
      恒返回 exhausted=False、remaining=inf。
    - source=="env"（内置共享 Key，来自 .env 的 DEEPSEEK_API_KEY）：
      按 quota_yuan 扣减赠送额度，用完 exhausted=True，由调用方提示用户改填自己的 Key。
    """
    cfg = effective_config()
    u = load_user_config()
    used = float(u.get("used_yuan", 0.0))
    quota = float(u.get("quota_yuan", FREE_QUOTA_YUAN))
    if cfg["source"] == "user":
        return {"used": used, "quota": quota, "remaining": float("inf"),
                "exhausted": False, "source": "user"}
    remaining = max(0.0, quota - used)
    return {"used": used, "quota": quota, "remaining": remaining,
            "exhausted": remaining <= 0, "source": "env"}


def add_usage_cost(yuan: float):
    """累加试用额度花费——只对「内置共享 Key」（source=="env"）计费；
    用户自填 Key（source=="user"）用自己的钱，不占用赠送额度。"""
    if effective_config()["source"] != "env":
        return
    u = load_user_config()
    u["used_yuan"] = round(float(u.get("used_yuan", 0.0)) + float(yuan), 6)
    save_user_config(u)


def list_models(base_url: str, api_key: str):
    """尝试列出该 key 可用的模型（多数 OpenAI 兼容厂商支持 /models）。返回 (ok, models, err)"""
    try:
        from openai import OpenAI
        c = OpenAI(api_key=api_key, base_url=base_url, timeout=15.0)
        ms = c.models.list()
        names = sorted({m.id for m in ms.data})
        return True, names, ""
    except Exception as e:
        return False, [], str(e)[:200]


DEEPSEEK_GUIDE = "https://platform.deepseek.com/api_keys"
