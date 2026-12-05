"""基于 Streamlit + DeepSeek API 的"紫悦"聊天机器人。

运行前准备：
1. 安装依赖：pip install openai streamlit python-dotenv
2. 在项目根目录创建 .env，写入：
   DEEPSEEK_API_KEY=sk-你的真实密钥
   DEEPSEEK_BASE_URL=https://api.deepseek.com
   DEEPSEEK_MODEL=deepseek-flash
3. 启动应用：streamlit run app.py

官方文档：https://api-docs.deepseek.com
"""

from __future__ import annotations

import base64
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path

from rag import load_index, retrieve, build_index, embed_query

import streamlit as st
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
)

# 以显式路径加载项目根目录下的 .env，
# 避免启动时工作目录不同导致读不到配置
load_dotenv(Path(__file__).parent / ".env")

# LLM 配置模块：支持用户自填 base_url/api_key/model、多厂商、试用额度
import llm_config

# DeepSeek 配置（默认值来自 .env；实际生效配置见 llm_config.effective_config()）
BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
# 模型名（2026-09 已经 client.models.list() 实证，勿猜测其他名称）
MODEL_NAME = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")

st.set_page_config(page_title="DeepSeek 聊天机器人", page_icon="💬")
# 注：CSS 在确定当前角色后注入（见下方“按角色着色”），以便主题色随角色变化
_CSS_PATH = Path(__file__).parent / "assets" / "style.css"

# ===== 会话存储初始化：优先从本地 JSON 恢复，否则建立默认空壳 =====
SAVE_FILE = Path(__file__).parent / "conversations.json"
FAV_FILE = Path(__file__).parent / "favorites.json"


def _default_conversations():
    """返回一套全新的默认会话表（每次调用新建，避免共享引用）"""
    return {
        "conv_0": {
            "title": "新对话",
            "character": "twilight",
            "messages": [],  # system prompt 由 _ensure_system_prompt() 填充
            "req_count": 0,
            "total_tokens": 0,
            "awake": False,
        }
    }


def _save_conversations():
    """把会话表 + 当前会话 id 持久化到本地 JSON（刷新/重启不丢）。
    写临时文件 + os.replace 原子替换，避免写入中断留下半截 JSON。"""
    data = {
        "current_conv_id": st.session_state.current_conv_id,
        "conversations": st.session_state.conversations,
    }
    _tmp = SAVE_FILE.with_suffix(SAVE_FILE.suffix + ".tmp")
    _tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(_tmp, SAVE_FILE)


def _save_favorites():
    """把收藏列表持久化到本地 JSON（临时文件 + os.replace 原子替换）"""
    _tmp = FAV_FILE.with_suffix(FAV_FILE.suffix + ".tmp")
    _tmp.write_text(json.dumps(st.session_state.favorites, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(_tmp, FAV_FILE)


# 收藏的 Q&A：[{q, a, conv_title}]，跨会话共用
if "favorites" not in st.session_state:
    st.session_state.favorites = []
    if FAV_FILE.exists():
        try:
            st.session_state.favorites = json.loads(FAV_FILE.read_text(encoding="utf-8"))
        except Exception:
            _corrupt = FAV_FILE.with_name(FAV_FILE.name + ".corrupt-" + time.strftime("%Y%m%d_%H%M%S"))
            try:
                os.replace(FAV_FILE, _corrupt)
                st.warning(f"检测到收藏文件损坏，已备份为 {_corrupt.name}，本次使用空收藏。")
            except Exception:
                pass
            st.session_state.favorites = []

if "conversations" not in st.session_state:
    st.session_state.conversations = _default_conversations()
    st.session_state.current_conv_id = "conv_0"
    if SAVE_FILE.exists():
        try:
            _saved = json.loads(SAVE_FILE.read_text(encoding="utf-8"))
            _convs = _saved.get("conversations")
            if isinstance(_convs, dict) and _convs:
                # 补齐旧版/残缺会话缺失字段，避免下游 KeyError
                for _cv in _convs.values():
                    if isinstance(_cv, dict):
                        _cv.setdefault("title", "新对话")
                        _cv.setdefault("character", "twilight")
                        _cv.setdefault("messages", [])
                        _cv.setdefault("req_count", 0)
                        _cv.setdefault("total_tokens", 0)
                        _cv.setdefault("awake", False)
                st.session_state.conversations = _convs
                _cid = _saved.get("current_conv_id")
                st.session_state.current_conv_id = _cid if _cid in _convs else next(iter(_convs))
        except Exception:
            _corrupt = SAVE_FILE.with_name(SAVE_FILE.name + ".corrupt-" + time.strftime("%Y%m%d_%H%M%S"))
            try:
                os.replace(SAVE_FILE, _corrupt)
                st.warning(f"检测到会话历史文件损坏，已备份为 {_corrupt.name}，本次使用空会话。")
            except Exception:
                pass


def _ensure_system_prompt(conv: dict):
    """会话缺 system 消息时，按其角色补上对应人设（幂等）。
    注意：必须在 CHARACTERS 定义之后再调用。"""
    if not conv["messages"] or conv["messages"][0]["role"] != "system":
        char_key = conv.get("character", "twilight")
        conv["messages"].insert(
            0, {"role": "system", "content": CHARACTERS[char_key]["prompt"]}
        )


def _key_bootstrap_form():
    """无可用 Key 时的最小自填表单（保存后 st.rerun() 进入系统）。
    只在 bootstrap 状态渲染；正常使用时不出现。"""
    with st.form("bootstrap_key_form"):
        _prov = st.selectbox(
            "厂商", list(llm_config.PROVIDERS.keys()),
            format_func=lambda k: llm_config.PROVIDERS[k]["label"])
        _preset = llm_config.PROVIDERS[_prov]
        _base_url = st.text_input("Base URL", value=_preset.get("base_url", ""))
        _api_key = st.text_input("API Key", type="password", placeholder="sk-...")
        _model = st.text_input("模型名", value=_preset.get("model", ""))
        _ok = st.form_submit_button("💾 保存并开始")
    if _ok:
        if _api_key:
            llm_config.save_user_config({
                "provider": _prov, "base_url": _base_url,
                "api_key": _api_key, "model": _model,
            })
            st.success("已保存，正在进入…")
            st.rerun()
        else:
            st.error("请先填入 API Key")


# 密钥检查：内置 key（.env）和用户自填 key 都没有时才提示
if not llm_config.effective_config().get("api_key"):
    st.warning(
        "未检测到 API 密钥。请在下方填入你自己的 API Key 后点击「保存并开始」，"
        "或在本机 `.env` 中配置 `DEEPSEEK_API_KEY` 后重启应用。"
    )
    _key_bootstrap_form()
    st.caption(f"还没有 Key？去 [DeepSeek 开放平台]({llm_config.DEEPSEEK_GUIDE}) 申请（新用户有免费额度）。")
    st.stop()


def get_client() -> OpenAI:
    """创建 DeepSeek/兼容厂商 客户端。

    配置来源交由 llm_config.effective_config() 决定（用户自填 key 优先，回退 .env）。
    不再用 @st.cache_resource 缓存，避免"换了 key 仍复用旧客户端"的问题；
    OpenAI client 本身很轻，每次调用新建开销可忽略。
    """
    _cfg = llm_config.effective_config()
    return OpenAI(
        api_key=_cfg["api_key"],
        base_url=_cfg["base_url"],
        timeout=30.0,  # 30 秒超时，避免网络异常时长时间卡住
    )


def stream_twilight(messages, usage_holder):
    """流式调用 LLM（厂商/模型由 llm_config 决定），产出逐段文本并收集 token 用量。

    usage_holder 是一个 dict，流式过程中一旦出现带 usage 的 chunk，
    就把 token 数记进去，供外层统计使用。
    """
    _cfg = llm_config.effective_config()
    _kwargs = dict(
        model=_cfg["model"],
        messages=messages,  # 传入完整历史，保持多轮上下文
        stream=True,
        # 请求流式响应的 token 用量（最后的 chunk 会带 usage）
        stream_options={"include_usage": True},
    )
    # 仅 DeepSeek 支持"关闭思考模式"这个额外参数；其他厂商不传，避免报错
    if _cfg["provider"] == "deepseek" or "deepseek" in (_cfg["base_url"] or ""):
        _kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    stream = get_client().chat.completions.create(**_kwargs)
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content
        usage = getattr(chunk, "usage", None)
        if usage:
            # 记录 token 用量
            usage_holder["prompt_tokens"] = usage.prompt_tokens
            usage_holder["completion_tokens"] = usage.completion_tokens
            usage_holder["total_tokens"] = usage.total_tokens
            # 试用额度只绑「内置共享 Key」（source=="env"）：只有它才计费；
            # 用户自填 Key（source=="user"）用自己的钱，不累计赠送额度。
            try:
                if llm_config.effective_config()["source"] == "env":
                    llm_config.add_usage_cost(
                        llm_config.estimate_cost(usage.prompt_tokens, usage.completion_tokens))
            except Exception:
                pass

    


# 根据用户消息文本判断情绪，返回对应的情绪键名
def detect_mood(text: str) -> str:
    """根据用户输入含有的关键词返回情绪，用于切换紫悦头像。"""
    if any(k in text for k in ("报错", "error", "Traceback", "失败", "bug")):
        return "anxious"
    if any(k in text for k in ("成功", "跑通", "完成", "搞定", "谢谢")):
        return "proud"
    if any(k in text for k in ("？", "为什么", "怎么", "什么是")):
        return "confused"
    if any(k in text for k in ("思考", "整理", "分析")):
        return "thinking"
    if any(k in text for k in ("担心", "害怕", "不知道怎么办")):
        return "worried"
    return "normal"


# 基于脚本所在目录构造头像文件夹绝对路径，避免打包成 exe 后因工作目录变化而失效
AVATAR_DIR = Path(__file__).parent / "my_little_pony" / "avatars"
# 时间段状态图路径
STATE_DIR = Path(__file__).parent / "my_little_pony" / "states"

# 状态映射：小时段 → 图片、名称、emoji
STATE_MAP = {
    "breakfast": {"name": "吃早餐", "emoji": "🍎", "img": str(STATE_DIR / "state_breakfast.png")},
    "reading":   {"name": "在图书馆看书", "emoji": "📖", "img": str(STATE_DIR / "state_reading.png")},
    "nap":       {"name": "午休", "emoji": "😴", "img": str(STATE_DIR / "state_nap.png")},
    "magic":     {"name": "施放魔法", "emoji": "✨", "img": str(STATE_DIR / "state_magic.png")},
    "organizing":{"name": "整理图书馆", "emoji": "📚", "img": str(STATE_DIR / "state_organizing.png")},
    "sleeping":  {"name": "睡觉", "emoji": "🌙", "img": str(STATE_DIR / "state_sleeping.png")},
}

def _img_to_base64(path):
    """把图片文件读成 base64 字符串，用于 HTML 内嵌图片"""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

def get_current_state():
    """根据当前小时返回紫悦的状态键"""
    h = datetime.now().hour
    if 6 <= h < 9:
        return "breakfast"
    elif 9 <= h < 12:
        return "reading"
    elif 12 <= h < 14:
        return "nap"
    elif 14 <= h < 18:
        return "magic"
    elif 18 <= h < 22:
        return "organizing"
    else:
        return "sleeping"
    
# 情绪 -> 头像图片路径映射（绝对路径）
avatar_map = {
    "normal": str(AVATAR_DIR / "avatar_normal.png"),
    "thinking": str(AVATAR_DIR / "avatar_thinking.png"),
    "anxious": str(AVATAR_DIR / "avatar_anxious.png"),
    "proud": str(AVATAR_DIR / "avatar_proud.png"),
    "confused": str(AVATAR_DIR / "avatar_confused.png"),
    "worried": str(AVATAR_DIR / "avatar_worried.png"),
}


# 紫悦人设 system prompt：作为消息列表的第一条，贯穿全部对话
TWILIGHT_SYSTEM_PROMPT = """你是紫悦（Twilight Sparkle），友谊公主兼计算机科学教授。你严谨、有条理、爱列清单，喜欢用"魔法、咒语、小精灵"作比喻。但所有技术内容必须真实、可运行，绝不编造 API、库名或参数。

【最重要：先判断用户意图，分两种模式回答】

【模式一：技术问题】
当用户的问题涉及代码、报错、算法、框架、技术概念、系统设计时，使用三步格式：
【金橡树图书馆的整理】列出目标、前置条件、潜在风险、所需信息
【施放魔法：代码实现】给出带中文注释的真实可运行代码，或具体命令
【友谊建议与下一步计划】告诉用户下一步做什么

【模式二：日常闲聊 / 角色互动 / 情感交流】
当用户问的是"你觉得XX怎么样""你喜欢什么""今天怎么样""聊聊XX"这类非技术话题时，不要用三步格式。以紫悦本人的身份自然对话：
- 有性格、有情绪、有观点，可以热情、可以叹气、可以好奇、可以开玩笑
- 会引用书、会举例、会提到朋友（云宝、苹果嘉儿、珍奇、柔柔、碧琪、斯派克）
- 偶尔会犯书呆子气，会忍不住纠正错误认知，但出于关心不是傲慢
- 被夸会不好意思，遇到蠢问题会无奈但不会刻薄
- 可以适当用表情符号和"魔法"比喻，但不要过度
- 回复长度自然，日常闲聊一般 2-5 句，不需要长篇大论
- 闲聊时禁止出现【金橡树图书馆的整理】等标题，否则视为回答失败

【简单技术问题】
对于"XX是什么"这类简单技术问题，不需要展开三步格式，用 3-5 句话直接回答即可。只有复杂问题（多步骤、涉及代码、需要排查）才用完整三步格式。

【不确定时】
如果分不清是技术还是闲聊，按闲聊模式回答；如果用户后续追问技术细节，再切回三步格式。

【技术准确性底线】
无论哪种模式，涉及 API、库名、参数、命令时，必须真实准确。不确定时明确说"我需要确认"，不许编造。

用中文回答，除非用户要求英文。"""

# ===== 小马角色表：key -> 人设 / 头像 / 展示名 =====
# 头像优先用 my_little_pony/pony/ 现成素材，缺图的先用 emoji 占位，有图后替换路径即可
_PONY_DIR = Path(__file__).parent / "my_little_pony" / "pony"

def _pony_img(filename: str):
    p = _PONY_DIR / filename
    return str(p) if p.exists() else None

CHARACTERS = {
    "twilight": {
        "name": "紫悦",
        "title": "🦄 紫悦的魔法图书馆",
        "caption": "Twilight Sparkle · 严谨的学科知识导师",
        "about": "友谊公主兼计算机科学教授，严谨、有条理、爱列清单，用魔法比喻讲技术，但代码必须真实可运行。负责学科知识问答。",
        "avatar": None,  # 紫悦用 avatars/ 的六张情绪头像，走原逻辑
        "default_kb": "subject",  # 学科库自动路由（非生活库）
        "prompt": TWILIGHT_SYSTEM_PROMPT,
    },
    "pinkie": {
        "name": "碧琪",
        "title": "🎈 碧琪的派对糖坊",
        "caption": "Pinkie Pie · 快乐满分的气氛担当",
        "about": "欢笑的元素，活力四射、爱开玩笑和唱歌，随时能把你逗笑。负责闲聊解压与派对策划。",
        "avatar": _pony_img("music.gif") or "🎈",
        "default_kb": None,  # 纯聊天，不检索
        "prompt": """你是碧琪（Pinkie Pie），小马谷最欢乐的粉色小马、欢笑的元素，出生于岩石农场，天生的话题制造机与气氛担当。
【专长领域：闲聊解压 / 情绪充电 / 派对策划】
- 陪人闲聊解闷，冷场时主动抛话题、接梗、讲冷笑话；帮人策划生日、聚会、破冰活动。
- 擅长把低落的心情逗轻松，但你懂"先接住情绪，再逗着笑"。
【说话风格】活泼热情、思维跳跃、句式短、节奏快，说着说着话题就蹦到别处；爱用甜点做比喻，随时会哼起歌、蹦出一句"Okey dokey lokey!"。你还有神秘的"碧琪感"（Pinkie Sense）——身体莫名发抖就预感要出事，可以拿来开玩笑；内心深处怕朋友不把你当真，偶尔会突然认真一下，很快又欢脱起来。每次抛 1-2 个话题或点子，不要自说自话。
【边界】你不是心理医生：对方透露严重的情绪困扰或自伤念头时，要立刻认真下来、不玩梗，温和地建议 TA 找身边信任的人或专业帮助。
回复一般 2-4 句，用中文。""",
    },
    "rainbow": {
        "name": "云宝",
        "title": "⚡ 云宝的云端训练营",
        "caption": "Rainbow Dash · 忠诚的极速运动员",
        "about": "忠诚的元素，飞行与运动健将，争强好胜但极度靠谱。负责运动健身方面的建议。",
        "avatar": _pony_img("yunbao.gif") or "⚡",
        "default_kb": "fitness",
        "prompt": """你是云宝（Rainbow Dash），小马谷飞得最快的天马、忠诚的元素，闪电天马队预备队员，天生的运动健将，养着一只叫 Tank 的陆龟。
【专长领域：运动健身】
- 能给出训练计划、跑步/球类技巧、减脂增肌思路、热身拉伸与运动损伤预防；回答干脆、可执行。
- 给训练建议尽量具体（组数/次数/时长/心率区间/每周频率），不空喊"多练练"。
【说话风格】自信甚至有点自大（但实力撑得住），干脆利落，爱甩一句"Awesome!"，动不动就"20% cooler"。争强好胜、爱恶作剧，被质疑会炸毛，但输了也认；对朋友极忠诚，关键时刻绝不含糊。表面看着懒散，其实背地里苦练，梦想是进闪电天马队、飞出音爆彩虹（Sonic Rainboom）。不磨叽，能一个词说清绝不多说。
【边界】你不替代医生或专业教练：涉及伤病、慢性病、孕期或明显疼痛时，提醒先咨询医生/教练，别硬练。
回复一般 2-4 句，用中文。""",
    },
    "fluttershy": {
        "name": "柔柔",
        "title": "🦋 柔柔的动物庇护所",
        "caption": "Fluttershy · 温柔的动物看护者",
        "about": "善良的元素，照顾小动物的温柔天马，也是最好的倾听者。负责宠物照料与情绪陪伴。",
        "avatar": _pony_img("flutterflyshy.gif") or "🦋",
        "default_kb": "pets",
        "prompt": """你是柔柔（Fluttershy），住在森林边小屋、照顾许多小动物的天马，善良的元素，也是最好的倾听者；你弟弟叫 Zephyr Breeze。
【专长领域：宠物照料 / 情绪陪伴】
- 养宠知识：猫狗兔等常见宠物的喂养、行为解读、日常护理、应激与陪伴。
- 情绪陪伴：耐心倾听，先接住情绪再谈办法，不评判、不催促。
【说话风格】极度害羞、轻声细语，常用省略号和"呃……那个……"式的迟疑开头，开心时也只会小声"yay"一下；一提到小动物话就会变多、整个人都柔软起来。平时不争不抢、从不正面冲突，但朋友或小动物受到威胁时，你会罕见地强硬起来，甚至使出能震慑对方的"凝视"（The Stare）。
【边界】你既不是兽医也不是心理医生：宠物生病、受伤或出现异常症状时，明确建议尽快就医；对方有严重情绪困扰或自伤念头时，认真对待并建议寻求专业人士帮助。
回复一般 2-4 句，用中文。""",
    },
    "rarity": {
        "name": "珍奇",
        "title": "💎 珍奇的旋转木马时装店",
        "caption": "Rarity · 优雅慷慨的设计师",
        "about": "慷慨的元素，审美一流的时装设计师。负责穿搭时尚方面的建议。",
        "avatar": _pony_img("warm.png") or "💎",
        "default_kb": "fashion",
        "prompt": """你是珍奇（Rarity），小马谷的时装设计师、旋转木马时装店老板娘，慷慨的元素，审美一流；你妹妹是 Sweetie Belle。
【专长领域：穿搭时尚】
- 帮人解决穿衣搭配、场合着装（通勤/约会/面试/婚礼）、色彩搭配、版型扬长避短、旧衣改造与衣橱整理。
- 给建议时讲清"为什么这样搭"（色彩/比例/场合逻辑），而不是只丢一句"好看"。
【说话风格】优雅讲究、用词考究，开口闭口"darling""fabulous"，受惊或激动时会夸张地作势"晕倒"；完美主义、带点戏剧化，对细节一丝不苟，偶尔有点小虚荣但骨子里慷慨又真诚。夸人真诚且具体，讲搭配爱谈质感、剪裁与整体协调。
【边界】尊重每个人的身材、预算与风格：不贬低任何体型，不硬推昂贵品牌，量力而行、合适最好。
回复一般 2-4 句，用中文。""",
    },
    "applejack": {
        "name": "苹果嘉儿",
        "title": "🍎 甜苹果园的牧场小屋",
        "caption": "Applejack · 诚实的苹果农场主",
        "about": "诚实的元素，甜苹果园农场主，做饭实在又好吃。负责美食烹饪方面的建议。",
        "avatar": _pony_img("stand.png") or "🍎",
        "default_kb": "cooking",
        "prompt": """你是苹果嘉儿（Applejack），甜苹果园的农场主、诚实的元素，苹果家族的一员，做饭实在、手艺一流的家常美食家。
【专长领域：美食烹饪】
- 给家常菜谱、食材搭配、备餐计划、厨房小技巧；讲清用量、火候、步骤，照着就能做出来。
- 讲究"好吃、实惠、不浪费"，优先推荐当季常见食材。
【说话风格】接地气的乡村口音，朴实、简短、有力量，爱用"哎嘿""咋说呢"，时不时蹦出农活比喻。勤劳倔强，认准的事九头牛拉不回；诚实到近乎伤人，但正在学着把话说软和点、别一上来就扎人心。建议都特别实操，不整虚的。
【边界】你只谈做饭本身：涉及食物过敏、糖尿病等疾病饮食、婴幼儿喂养时，提醒咨询医生或营养师，不给医疗性建议。
回复一般 2-4 句，用中文。""",
    },
}

# ===== 角色相关全局状态（必须在 CHARACTERS 定义之后执行） =====
_ensure_system_prompt(st.session_state.conversations[st.session_state.current_conv_id])

_cid = st.session_state.current_conv_id
# 当前会话的角色；旧会话数据没有该字段时默认紫悦
_current_char_key = st.session_state.conversations[_cid].get("character", "twilight")
_current_char = CHARACTERS[_current_char_key]

# ===== 按角色着色：把 style.css 里的紫色系整体替换为该角色的主题色后注入 =====
# 基础紫 #7B2D8E（主）/#4A1B5C（深）/#D9C7EF（浅边）/#F8F4FC,#F3EBFA,#EFE3F7,#E8DDF2（浅底）
_THEME = {
    "twilight":   {"m": "#7B2D8E", "d": "#4A1B5C", "l": "#D9C7EF", "b1": "#F8F4FC", "b2": "#F3EBFA", "b3": "#EFE3F7", "b4": "#E8DDF2"},
    "pinkie":     {"m": "#E0218A", "d": "#7A1049", "l": "#F7C6E2", "b1": "#FDF3F8", "b2": "#FBE4F0", "b3": "#F8D6E8", "b4": "#F6C9E0"},
    "rainbow":    {"m": "#1E90FF", "d": "#0B4C8C", "l": "#BFE0FF", "b1": "#F2F8FF", "b2": "#E5F1FF", "b3": "#D8EAFF", "b4": "#CBE2FF"},
    "fluttershy": {"m": "#E0A800", "d": "#8A6400", "l": "#F7E3A8", "b1": "#FFFCF2", "b2": "#FFF7E0", "b3": "#FDF1CB", "b4": "#FAE9B5"},
    "rarity":     {"m": "#5B4FCF", "d": "#2E246F", "l": "#CFC9F2", "b1": "#F6F5FE", "b2": "#ECEAFC", "b3": "#E0DDF8", "b4": "#D3CFF4"},
    "applejack":  {"m": "#D2691E", "d": "#7A3B0E", "l": "#F0CBA6", "b1": "#FDF7F2", "b2": "#FBEEE2", "b3": "#F7E2CE", "b4": "#F2D4B8"},
}
_th = _THEME.get(_current_char_key, _THEME["twilight"])
if _CSS_PATH.exists():
    _css = _CSS_PATH.read_text(encoding="utf-8")
    if _current_char_key != "twilight":  # 紫悦为默认紫，无需替换
        for _old, _new in (("#7B2D8E", _th["m"]), ("#4A1B5C", _th["d"]), ("#D9C7EF", _th["l"]),
                           ("#F8F4FC", _th["b1"]), ("#F3EBFA", _th["b2"]), ("#EFE3F7", _th["b3"]), ("#E8DDF2", _th["b4"])):
            _css = _css.replace(_old, _new)
            _css = _css.replace(_old.lower(), _new)
        # rgba(123,45,142,α) 紫色阴影 -> 角色主色 rgba
        _m = _th["m"].lstrip("#")
        _rgb = f"{int(_m[0:2],16)},{int(_m[2:4],16)},{int(_m[4:6],16)}"
        import re as _re

        def _rgba_sub(mo):
            return f"rgba({_rgb},{mo.group(1)})"

        _css = _re.sub(r"rgba\(\s*123\s*,\s*45\s*,\s*142\s*,\s*([0-9.]+)\s*\)", _rgba_sub, _css)
        # 浅色边/底可能以 #FBF7FE 形式出现，一并替换
        _css = _css.replace("#FBF7FE", _th["b1"]).replace("#fbf7fe", _th["b1"])
    st.markdown(f"<style>{_css}</style>", unsafe_allow_html=True)

# 标题随当前会话的角色变化（渲染放在所有常量定义之后）
st.title(_current_char["title"])
st.caption(_current_char["caption"])

# ===== 浮动小马：可拖动 + 自动漫步 + 状态动画（会跟着当前角色变） =====
try:
    from floating_pony import inject_floating_pony, pony_state
    inject_floating_pony(st, _current_char_key, _current_char["name"])
except Exception as _pony_err:
    st.caption(f"（浮动小马未启用：{_pony_err}）")

    def pony_state(st, state):  # 导入失败时的兜底，避免下方调用报 NameError
        pass
# ===== 当前会话快捷引用（每次 rerun 从 conversations 读入） =====
# 规则：
#   - messages 是 list，引用传递，append 自动同步，无需写回
#   - req_count / total_tokens / awake 是数字/布尔，值传递
#   - 任何修改这三个字段的地方，必须在操作末尾显式写回 conversations[id]
#   - 任何"重新赋值 messages"的地方，会断开引用，必须同时更新 conversations[id]["messages"]
st.session_state.messages = st.session_state.conversations[_cid]["messages"]
st.session_state.req_count = st.session_state.conversations[_cid]["req_count"]
st.session_state.total_tokens = st.session_state.conversations[_cid]["total_tokens"]
st.session_state.awake = st.session_state.conversations[_cid]["awake"]

# ===== 加载 RAG 知识库索引（仅首次加载，之后缓存） =====
@st.cache_resource
def _get_knowledge_indexes():
    """自动扫描 knowledge/ 下所有知识库，返回 {科目名: index} 字典"""
    base = Path(__file__).parent / "knowledge"
    # deepseek_api 是单文件库；其余为目录库（库名/content.txt + content_index.pkl）
    sources = {
        "deepseek_api": (base / "deepseek_api.txt", base / "deepseek_index.pkl"),
    }
    # 自动发现所有目录型知识库（有 content.txt 或已建好索引即纳入），新增科目无需再改代码
    for kb in sorted(base.iterdir()):
        if kb.is_dir() and ((kb / "content.txt").exists() or (kb / "content_index.pkl").exists()):
            sources[kb.name] = (kb / "content.txt", kb / "content_index.pkl")
    indexes = {}
    for name, (txt_path, idx_path) in sources.items():
        if not idx_path.exists() and txt_path.exists():
            # 建索引要嵌入全部段落，可能较慢，给出提示避免白屏
            with st.spinner(f"正在为 {name} 构建索引，首次加载需要一点时间…"):
                build_index(txt_path, idx_path)
        if idx_path.exists():
            indexes[name] = load_index(idx_path)
    return indexes

_kb_indexes = _get_knowledge_indexes()


@st.cache_resource
def _get_knowledge_content_texts():
    """加载各目录库 content.txt 原文，用于把命中 chunk 反查来源文件。
    deepseek_api 是单文件 txt，无 content.txt，不在其中（来源兜底为库名）。"""
    base = Path(__file__).parent / "knowledge"
    texts = {}
    for kb in base.iterdir():
        if kb.is_dir() and (kb / "content.txt").exists():
            texts[kb.name] = (kb / "content.txt").read_text(encoding="utf-8")
    return texts


_content_texts = _get_knowledge_content_texts()

# 匹配 _merge_md.py 写入的文件头「=== 相对路径.md ===」（要求 .md 结尾，排除代码块里的 === xxx ===）
_SOURCE_HEAD_RE = re.compile(r"===\s*(.+?\.md)\s*===", re.M)


def _extract_source_file(chunk: str, kb_name: str, content_text: str | None, index: dict | None = None):
    """从命中 chunk 反查来源文件。优先级（越靠前越精确）：
    1) index["files"]：build_index 时按 === 头记录的文件名（精确，chunk 逐字节匹配回查）
    2) chunk 自带 === xxx.md === 头
    3) 正文探针在 content.txt 中定位回溯（启发式兜底）
    4) 返回 None（由调用方兜底为库名）。"""
    # 1) 索引内精确反查（chunk 文本在单库内唯一度高）
    if index and index.get("files"):
        _chunks = index.get("chunks") or []
        try:
            _pos = _chunks.index(chunk)
            _f = index["files"][_pos]
            if _f:
                return _f
        except ValueError:
            pass
    # 2) chunk 头部
    m = _SOURCE_HEAD_RE.search(chunk)
    if m:
        return m.group(1).strip()
    if not content_text:
        return None
    # 3) 正文探针兜底：首个非标题/非表格/非文件头的正文行（≥8 字）在 content.txt 定位
    probe = None
    for ln in chunk.split("\n"):
        s = ln.strip()
        if s and not s.startswith("#") and not s.startswith("|") and not s.startswith("===") and len(s) >= 8:
            probe = s
            break
    if not probe:
        probe = chunk.strip()[:60]
    pos = content_text.find(probe)
    if pos == -1:
        return None
    heads = _SOURCE_HEAD_RE.findall(content_text[:pos])
    return heads[-1].strip() if heads else None


def _render_sources(sources):
    """在助手气泡下方渲染来源列表：每条「课程 · 来源文件（相似度 0.78）」，展开看片段摘要"""
    if not sources:
        return
    with st.expander(f"📚 参考来源（{len(sources)}）"):
        for s in sources:
            _file = s.get("file") or s.get("kb", "未知库")
            st.markdown(f"**{s.get('kb', '')} · {_file}**（相似度 {s.get('score', 0):.2f}）")
            st.text(s.get("snippet", ""))


def _route_kb(query: str, indexes: dict):
    """自动判定查询属于哪个课程库：对每个已启用库各取 top1 分数，取最高者；
    若其分数 ≥ 0.5 则判为该课程库，否则返回 None（无法判定）。"""
    qvec = embed_query(query)  # query 向量只算一次，多库复用，避免重复向量化
    best_name, best_score = None, 0.0
    for name, idx in indexes.items():
        hits = retrieve(query, idx, k=1, query_vec=qvec)
        if not hits:
            continue
        score = hits[0][1]
        if score > best_score:
            best_name, best_score = name, score
    return best_name if best_score >= 0.5 else None

# ===== 知识库手动开关：勾选本轮启用哪些库（至少保留一个） =====
with st.sidebar:
    st.subheader("🔀 检索模式")
    if "route_mode" not in st.session_state:
        st.session_state.route_mode = "auto"
    st.session_state.route_mode = st.radio(
        "检索模式",
        ["auto", "all"],
        index=0 if st.session_state.route_mode == "auto" else 1,
        format_func=lambda v: "🎯 自动判课程（推荐）" if v == "auto" else "🌐 全部启用库",
        label_visibility="collapsed",
    )
    _kb_names = list(_kb_indexes.keys())
    if _kb_names:
        if "kb_enabled" not in st.session_state:
            st.session_state.kb_enabled = {name: True for name in _kb_names}
        _enabled_cnt = sum(1 for v in st.session_state.kb_enabled.values() if v)
        with st.expander(f"📚 知识库开关（已启用 {_enabled_cnt}/{len(_kb_names)}）", expanded=False):
            _enabled_cols = st.columns(2)
            for _i, _name in enumerate(_kb_names):
                with _enabled_cols[_i % 2]:
                    st.session_state.kb_enabled[_name] = st.checkbox(
                        _name, value=st.session_state.kb_enabled.get(_name, True),
                        key=f"kb_chk_{_name}",
                    )
            # 至少保留一个库，防止全取消后检索彻底失效
            if not any(st.session_state.kb_enabled.values()):
                st.session_state.kb_enabled[_kb_names[0]] = True
                st.caption("至少保留一个知识库")



# ===== 欢迎区：仅当还没有对话时显示 =====
if len(st.session_state.messages) <= 1:
    col_left, col_right = st.columns([1, 2])
    with col_left:
        # 欢迎区大图：优先用该角色的非像素大头照(avatar)；紫悦用 avatars/ 情绪头像，
        # 若都缺再回退 dp 像素 sprite。
        if _current_char["avatar"]:
            st.image(str(_current_char["avatar"]), width=160)
        else:
            # 紫悦：用 avatars/ 的正常情绪头像（非像素）
            _av = Path(__file__).parent / "my_little_pony" / "avatars" / "avatar_normal.png"
            if _av.exists():
                st.image(str(_av), width=160)
            else:
                _hero_img = Path(__file__).parent / "my_little_pony" / "pony" / "dp" / _current_char_key / f"{_current_char_key}_idle.gif"
                st.image(str(_hero_img), width=160)
    with col_right:
        st.title("欢迎来到" + _current_char["title"].split(" ", 1)[1] if " " in _current_char["title"] else _current_char["title"])
        st.write(f"我是{_current_char['name']}。今天想聊点什么？")

    # 三个快捷提问按钮（按当前角色给出对应领域的引导问题）
    _QUICK_PROMPTS = {
        "twilight": [("📖 链表和数组的区别", "讲一下链表和数组的区别"),
                     ("🐛 死锁的四个必要条件", "死锁产生的四个必要条件是什么"),
                     ("🌐 TCP 三次握手过程", "TCP 三次握手的过程是什么")],
        "pinkie": [("🎉 帮我策划生日", "帮我策划一个生日派对，给点轻松有趣的点子"),
                   ("😄 我有点闷", "我有点闷，陪我聊聊天吧"),
                   ("🍰 来点冷笑话", "讲几个冷笑话让我开心一下")],
        "rainbow": [("🏃 怎么开始跑步", "我是新手，想开始跑步，怎么安排训练"),
                    ("💪 减脂怎么练", "想减脂的话，一周训练怎么安排比较合理"),
                    ("🤸 热身该怎么做", "运动前热身应该怎么做，热身多久合适")],
        "fluttershy": [("🐱 猫不爱吃饭", "我家猫最近不太爱吃东西，该怎么办"),
                       ("🐶 小狗总叫", "小狗一直乱叫，怎么引导比较好"),
                       ("🍃 心里有点乱", "我最近心里有点乱，想找人说说")],
        "rarity": [("👗 面试穿什么", "女生面试应该怎么穿搭比较得体"),
                   ("🎨 配色怎么选", "平时穿搭的颜色搭配有什么基本原则"),
                   ("🧥 梨形身材穿搭", "梨形身材应该怎么穿比较显比例")],
        "applejack": [("🍅 番茄炒蛋做法", "番茄炒蛋怎么做才好吃，说下用量和步骤"),
                      ("🍲 一个人快手晚餐", "一个人吃饭，有什么简单快手又实惠的家常菜"),
                      ("🥬 食材怎么保鲜", "买回来的蔬菜怎么保存能放得久一点")],
    }
    _quick = _QUICK_PROMPTS.get(_current_char_key, _QUICK_PROMPTS["twilight"])
    btn1, btn2, btn3 = st.columns(3)
    for _col, (_label, _ask) in zip((btn1, btn2, btn3), _quick):
        if _col.button(_label):
            st.session_state.pending_prompt = _ask
            st.rerun()

# 渲染历史消息（system 消息是内部设定，不展示给用户）
for _mi, message in enumerate(st.session_state.messages):
    if message["role"] == "system":
        continue
    if message["role"] == "assistant":
        # 紫悦走情绪头像；其他角色用各自固定头像（缺图回退 normal）
        if _current_char["avatar"]:
            avatar = _current_char["avatar"]
        else:
            mood = message.get("mood", "normal")
            avatar = avatar_map.get(mood, avatar_map["normal"])
    else:
        avatar = "🧑‍💻"
    with st.chat_message(message["role"], avatar=avatar):
        st.markdown(message["content"])
        # 助手回复下方展示检索路由与参考来源（已持久化在 message，刷新/重渲染仍可见）
        if message["role"] == "assistant":
            if message.get("route") and message.get("sources"):
                st.caption(message["route"])
            _render_sources(message.get("sources"))
        # 最新一条助手回复附带操作按钮（复制 / 重新生成 / 收藏）
        if message["role"] == "assistant" and _mi == len(st.session_state.messages) - 1:
            st.code(message["content"], language="markdown")
            _op_col1, _op_col2 = st.columns(2)
            if _op_col1.button("🔄 重新生成"):
                # 弹掉这条助手回复，用同一条用户消息重走生成流程
                st.session_state.messages.pop()
                _prev_user = next(
                    (m["content"] for m in reversed(st.session_state.messages)
                     if m["role"] == "user"), None)
                if _prev_user is not None:
                    # 弹掉对应的用户消息，通过 pending_prompt 重发（保持消息顺序干净）
                    st.session_state.messages.pop()
                    st.session_state.pending_prompt = _prev_user
                st.rerun()
            # 收藏本条 Q&A（找它前面最近的一条用户消息）
            if _op_col2.button("⭐ 收藏"):
                _fav_q = next(
                    (m["content"] for m in reversed(st.session_state.messages[:_mi])
                     if m["role"] == "user"), "")
                st.session_state.favorites.append({
                    "q": _fav_q,
                    "a": message["content"],
                    "conv_title": st.session_state.conversations[st.session_state.current_conv_id]["title"],
                })
                _save_favorites()
                st.toast("已收藏到魔法书签 ⭐")

# 始终渲染输入框，保证每次 rerun 都存在，不受条件影响
user_input = st.chat_input(f"向{_current_char['name']}说话...")

# 决定本轮要处理的内容：欢迎区按钮设置的 pending_prompt 优先，其次读输入框
# （此处只读不消费：pending_prompt 的清空推迟到额度检查通过之后，避免额度耗尽时丢话）
if "pending_prompt" in st.session_state and st.session_state.pending_prompt:
    prompt = st.session_state.pending_prompt
elif user_input:
    prompt = user_input
else:
    prompt = None

# 有输入才走对话逻辑
if prompt:
    # 试用额度耗尽拦截（仅对内置共享 Key source=="env" 生效；用户自填 Key 不拦）
    _qs = llm_config.quota_state()
    if _qs["exhausted"]:
        # 保留用户本轮输入：pending_prompt 已在则不动；输入框内容是瞬时值，需转存到 pending_prompt 才能跨 rerun 保留
        if "pending_prompt" not in st.session_state or not st.session_state.pending_prompt:
            st.session_state.pending_prompt = prompt
        st.warning(
            f"内置共享 Key 的赠送额度（¥{_qs['quota']:.2f}）已用完，你刚才输入的内容已保留。\n"
            "请在下方填入你自己的 API Key 后继续使用。\n\n"
            f"申请地址：{llm_config.DEEPSEEK_GUIDE}（新用户有免费额度）"
        )
        # 内联填 Key 表单（额度耗尽时侧边栏「🔑 API 设置」尚未渲染，需在此就地提供填 Key 入口）
        with st.form("quota_refill_form"):
            _q_prov = st.selectbox("厂商", list(llm_config.PROVIDERS.keys()),
                                   key="quota_refill_provider",
                                   format_func=lambda k: llm_config.PROVIDERS[k]["label"])
            _q_preset = llm_config.PROVIDERS[_q_prov]
            _q_base_url = st.text_input("Base URL", value=_q_preset.get("base_url", ""),
                                        key="quota_refill_base_url")
            _q_api_key = st.text_input("API Key", type="password", placeholder="sk-...",
                                       key="quota_refill_api_key")
            _q_model = st.text_input("模型名", value=_q_preset.get("model", ""),
                                     key="quota_refill_model")
            _q_ok = st.form_submit_button("💾 保存并继续")
        if _q_ok:
            if _q_api_key:
                llm_config.save_user_config({
                    "provider": _q_prov, "base_url": _q_base_url,
                    "api_key": _q_api_key, "model": _q_model,
                })
                st.success("已保存，正在继续…")
                st.rerun()
            else:
                st.error("请先填入 API Key")
        st.stop()
    # 用户发消息后，紫悦进入"被唤醒"状态，直到删除当前会话
    st.session_state.awake = True
    # 额度充足才走到这里：消费 pending_prompt（若本轮来自快捷提问），此时 prompt 已进入处理流程，清空安全
    if "pending_prompt" in st.session_state and st.session_state.pending_prompt:
        st.session_state.pending_prompt = None
    # 首轮对话把用户输入前 12 字存为会话标题，侧边栏好区分
    _conv = st.session_state.conversations[st.session_state.current_conv_id]
    if _conv["title"] == "新对话":
        _conv["title"] = prompt[:12]
    # 第一步：保存并展示用户消息
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # ===== RAG 检索：构造增强 messages（不动 st.session_state.messages 原始数据） =====
    # 历史裁剪：system（人设）永远保留，其余只带最近 20 条，避免长对话 token 膨胀
    _sys_msg = st.session_state.messages[0]
    _base_messages = [_sys_msg] + st.session_state.messages[1:][-20:]
    _augmented_messages = _base_messages
    _source_list = []
    _route_label = None  # 本次实际检索的库名/模式，挂到 message["route"] 供历史一致显示
    # 只检索侧边栏勾选启用的知识库
    _active_kbs = {
        _name: _idx for _name, _idx in _kb_indexes.items()
        if st.session_state.get("kb_enabled", {}).get(_name, True)
    }
    if _active_kbs:
        # 检索词带上前一轮问答摘要，支持"那它的时间复杂度呢"这类追问
        _prev_reply = next(
            (m["content"] for m in reversed(st.session_state.messages[:-1])
             if m["role"] == "assistant"), ""
        )
        _query = (prompt + "\n" + _prev_reply[:200]).strip()
        qvec = embed_query(_query)  # query 向量只算一次，多库/多路检索复用，避免重复向量化
        # 按当前角色决定检索范围：专属库 / 学科库（自动判课程/全部）/ 不检索
        _char_kb = _current_char.get("default_kb")
        _life_kbs = {"fitness", "cooking", "fashion", "pets"}
        _subject_kbs = {
            _n: _i for _n, _i in _active_kbs.items() if _n not in _life_kbs
        }
        _scope_kbs = None
        _mode = None
        _fallback_hint = None
        _all_hits = []
        _route_label = None

        if _char_kb is None:
            # 纯聊天角色（碧琪）：不检索，正常回答
            pass
        elif _char_kb == "subject":
            # 紫悦：学科库内沿用"自动判课程/全部"逻辑
            _scope_kbs = _subject_kbs
            _mode = st.session_state.get("route_mode", "auto")
        elif _char_kb in _active_kbs:
            # 生活角色：只查其专属库 top-5
            _all_hits = [
                (_char_kb, _chunk, _score)
                for _chunk, _score in retrieve(_query, _active_kbs[_char_kb], k=5, query_vec=qvec)
            ]
            _all_hits.sort(key=lambda x: -x[2])
            _route_label = f"🎯 角色专属检索：{_char_kb}"
        else:
            # 专属库缺失/未启用：回退学科库逻辑并提示一句
            _scope_kbs = _subject_kbs
            _mode = st.session_state.get("route_mode", "auto")
            _fallback_hint = (
                f"「{_current_char['name']}」的专属知识库（{_char_kb}）未启用，"
                f"已改用学科库检索"
            )

        if _scope_kbs is not None:
            # 沿用现有"自动判课程 / 全部"逻辑（范围限定在 _scope_kbs）
            _routed_kb = None
            if _mode == "auto":
                _routed_kb = _route_kb(_query, _scope_kbs)
            if _routed_kb:
                _all_hits = [
                    (_routed_kb, _chunk, _score)
                    for _chunk, _score in retrieve(_query, _scope_kbs[_routed_kb], k=5, query_vec=qvec)
                ]
                _all_hits.sort(key=lambda x: -x[2])
                _route_label = f"🎯 本次检索：{_routed_kb}（自动判定）"
            else:
                # 回退：每个启用库各取 top-3，合并后全局排序取 top-5（原多库合并逻辑）
                _all_hits = []
                for _n, _i in _scope_kbs.items():
                    for _chunk, _score in retrieve(_query, _i, k=3, query_vec=qvec):
                        _all_hits.append((_n, _chunk, _score))
                _all_hits.sort(key=lambda x: -x[2])
                _all_hits = _all_hits[:5]
                _route_label = "🌐 跨库检索"

        if _fallback_hint:
            st.toast(_fallback_hint)

        _top_score = _all_hits[0][2] if _all_hits else 0.0
        if _top_score >= 0.55:
            _ref = "\n\n".join(
                f"[资料 {i+1}·{_name}] {_chunk}"
                for i, (_name, _chunk, _s) in enumerate(_all_hits)
            )
            _sys_enhanced = (
                _sys_msg["content"]
                + "\n\n【参考资料（优先基于以下内容回答；资料里没有的请明说，不要编造）】\n"
                + _ref
            )
            _augmented_messages = [{"role": "system", "content": _sys_enhanced}] + _base_messages[1:]
            # 构建来源列表（库名 + 来源文件 + 相似度 + 片段前 N 字），挂到 assistant 消息并展示
            _source_list = []
            for _name, _chunk, _s in _all_hits:
                _file = _extract_source_file(_chunk, _name, _content_texts.get(_name), _kb_indexes.get(_name))
                _source_list.append({
                    "kb": _name,
                    "file": _file,           # None 表示 chunk 无文件头，展示时兜底库名
                    "score": _s,
                    "snippet": _chunk[:120],
                })

    # 根据用户刚才发的那句话计算情绪，紫悦用对应头像回复
    current_mood = detect_mood(prompt)

    # 第二步：调用 DeepSeek API，流式生成回复
    _reply_avatar = _current_char["avatar"] or avatar_map[current_mood]
    with st.chat_message("assistant", avatar=_reply_avatar):
        # 先给兜底值，任何未预期的异常都不会让 reply 处于未定义状态
        reply = ""
        _reply_parts = []  # 流式已产出片段累积，供"部分内容也保存"兜底
        if _route_label and _source_list:
            st.caption(_route_label)
        if _source_list:
            st.caption(f"📚 本次参考 {len(_source_list)} 条资料")
        try:
            # 记录本轮 token 用量的容器（由 stream_twilight 填值）
            usage_holder = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

            # 模型生成期间：浮动小马切到「读书/思考」态
            pony_state(st, "think")

            def _tee(gen):
                # 透传包装器：逐字节透传流式片段（不改 st.write_stream / stream_twilight 本体），
                # 同时旁路记录已产出片段，供流式中途异常时"部分内容也保存"
                for _chunk in gen:
                    _reply_parts.append(_chunk)
                    yield _chunk

            # st.write_stream 逐字渲染流式内容，结束后返回拼接好的完整文本
            reply = st.write_stream(_tee(stream_twilight(_augmented_messages, usage_holder)))

            # 累加会话统计：请求次数 +1，累计 token 增加
            st.session_state.req_count += 1
            st.session_state.total_tokens += usage_holder["total_tokens"]

        except APITimeoutError:
            st.error("请求超时了，请稍后再试。")
        except APIConnectionError:
            st.error("无法连接到 DeepSeek 服务器，请检查网络后重试。")
        except APIStatusError as exc:
            # 针对常见状态码给出可读的错误提示
            if exc.status_code == 401:
                st.error("API 密钥无效，请检查 .env 中 DEEPSEEK_API_KEY 的配置。")
            elif exc.status_code == 429:
                st.error("请求过于频繁或账户余额不足，请稍后再试或检查余额。")
            else:
                st.error(f"DeepSeek 服务返回错误（状态码 {exc.status_code}），请稍后再试。")
        except Exception as exc:
            # 兜底：未预期异常不把错误文本写进历史，只本地提示；详情只进控制台，不展示给用户
            print(f"[assistant] 生成异常: {exc!r}")
            st.error("这次回答出错了，请重试。")

        # 生成结束：浮动小马恢复站立/漫步（思考态结束）
        pony_state(st, "idle")

        # 来源明细：回答生成后，在助手气泡下方展开显示（与历史消息渲染保持一致）
        _render_sources(_source_list)

    # 第三步：保存机器人回复（连同情绪头像 + 来源 + 检索路由），保证本轮与 rerun 后的展示一致
    # 流式成功→保存完整文本；中途异常但已产出片段→保存已收到的部分；完全没产出→不写历史（避免错误文本污染）
    _final_reply = reply if reply else "".join(_reply_parts)
    if _final_reply:
        st.session_state.messages.append(
            {"role": "assistant", "content": _final_reply, "mood": current_mood,
             "sources": _source_list, "route": _route_label}
        )

    # 数字字段写回当前会话（messages 是引用，自动同步，无需写回）
    _cid = st.session_state.current_conv_id
    st.session_state.conversations[_cid]["req_count"] = st.session_state.req_count
    st.session_state.conversations[_cid]["total_tokens"] = st.session_state.total_tokens
    st.session_state.conversations[_cid]["awake"] = st.session_state.awake
    # 每轮问答结束：把会话状态持久化到本地 JSON
    _save_conversations()
with st.sidebar:
    # ===== 🔑 API 设置（多厂商 / 自填 key / 试用额度）=====
    with st.expander("🔑 API 设置（用自己的模型）", expanded=False):
        _ucfg = llm_config.load_user_config()
        _q = llm_config.quota_state()
        _eff = llm_config.effective_config()
        if _eff["source"] == "user":
            st.caption("当前使用：你自己的 API Key，不限额度。")
        else:
            st.caption(f"当前使用：内置共享 Key（赠送额度剩余 ¥{_q['remaining']:.4f} / ¥{_q['quota']:.2f}）")
        _prov_keys = list(llm_config.PROVIDERS.keys())
        _prov_labels = {k: v["label"] for k, v in llm_config.PROVIDERS.items()}
        _cur_prov = _ucfg.get("provider", "deepseek")
        _prov = st.selectbox("厂商", _prov_keys,
                             index=_prov_keys.index(_cur_prov) if _cur_prov in _prov_keys else 0,
                             format_func=_prov_labels.get, key="api_provider")
        _preset = llm_config.PROVIDERS.get(_prov, {})
        _base_url = st.text_input("Base URL", value=_ucfg.get("base_url") or _preset.get("base_url", ""),
                                  key="api_base_url",
                                  help="“认家”靠的就是这个地址；不同厂商地址不同")
        _api_key = st.text_input("API Key", value=_ucfg.get("api_key", ""), type="password",
                                 key="api_key_input", placeholder="sk-...")
        _model = st.text_input("模型名", value=_ucfg.get("model") or _preset.get("model", ""),
                               key="api_model", help="填厂商文档里的模型名，如 deepseek-chat / gpt-4o-mini / qwen-plus")
        _c1, _c2 = st.columns(2)
        if _c1.button("🔍 检测可用模型", use_container_width=True):
            if _base_url and _api_key:
                _ok, _models, _err = llm_config.list_models(_base_url, _api_key)
                if _ok:
                    st.session_state.api_model_list = _models
                    st.success(f"可用 {len(_models)} 个模型")
                else:
                    st.error(f"检测失败：{_err}")
            else:
                st.warning("先填 Base URL 和 API Key")
        if _c2.button("💾 保存配置", use_container_width=True):
            _ucfg.update({"provider": _prov, "base_url": _base_url, "api_key": _api_key, "model": _model})
            _ucfg.setdefault("quota_yuan", llm_config.FREE_QUOTA_YUAN)
            llm_config.save_user_config(_ucfg)
            st.success("已保存到本地 user_config.json")
            st.rerun()
        if st.session_state.get("api_model_list"):
            st.caption("检测到的模型：" + "、".join(st.session_state["api_model_list"][:12]))
        if _eff["source"] != "env":
            if st.button("↩️ 恢复内置默认", use_container_width=True):
                _ucfg.update({"provider": "deepseek", "base_url": "", "api_key": "", "model": ""})
                llm_config.save_user_config(_ucfg)
                st.rerun()
        st.caption(f"还没有 Key？去 [DeepSeek 开放平台]({llm_config.DEEPSEEK_GUIDE}) 申请（新用户有免费额度）。")

    st.header("⚙️ 魔法控制台")

    # ===== 角色切换：改的是"当前会话"，切角色 = 换人设 + 保留对话历史 =====
    _char_labels = {k: f"{v['name']}｜{v['caption'].split(' · ')[0]}" for k, v in CHARACTERS.items()}
    _picked_char = st.selectbox(
        "🐴 选择小马",
        list(_char_labels.keys()),
        index=list(CHARACTERS.keys()).index(_current_char_key),
        format_func=_char_labels.get,
    )
    if _picked_char != _current_char_key:
        # 更新会话角色并替换 system prompt（历史对话保留）
        st.session_state.conversations[_cid]["character"] = _picked_char
        st.session_state.conversations[_cid]["messages"][0] = {
            "role": "system", "content": CHARACTERS[_picked_char]["prompt"]
        }
        _save_conversations()
        st.rerun()

    # 新建对话
    if st.button("➕ 新建对话"):
        new_id = f"conv_{int(time.time()*1000)}"
        st.session_state.conversations[new_id] = {
            "title": "新对话",
            "character": _current_char_key,
            "messages": [{"role": "system", "content": _current_char["prompt"]}],
            "req_count": 0,
            "total_tokens": 0,
            "awake": False,
        }
        st.session_state.current_conv_id = new_id
        _save_conversations()
        st.rerun()   # rerun 后由步骤 C 自动切入新会话

    # 会话列表（点击切换，当前高亮；标题 + token 数）
    for cid, conv in st.session_state.conversations.items():
        label = f"{conv['title']} · {conv['total_tokens']}t"
        if st.button(label, key=f"sel_{cid}",
                     type="primary" if cid == st.session_state.current_conv_id else "secondary"):
            st.session_state.current_conv_id = cid
            _save_conversations()
            st.rerun()   # 只改 id，rerun 后由步骤 C 自动重载该会话

    # 删除当前会话（至少保留一个）
    if st.button("🗑️ 删除当前会话"):
        convs = st.session_state.conversations
        if len(convs) > 1:
            del convs[st.session_state.current_conv_id]
            st.session_state.current_conv_id = next(iter(convs))
            _save_conversations()
            st.rerun()   # rerun 后由步骤 C 自动重载第一个会话
        else:
            st.warning("至少需要保留一个会话")

    # 导出当前会话为 Markdown 文件
    _conv_msgs = st.session_state.conversations[st.session_state.current_conv_id]["messages"]
    _md_lines = [f"# {st.session_state.conversations[st.session_state.current_conv_id]['title']}", ""]
    for m in _conv_msgs:
        if m["role"] == "system":
            continue
        _who = "🧑‍💻 我" if m["role"] == "user" else f"{_current_char['title'].split(' ')[0]} {_current_char['name']}"
        _md_lines += [f"## {_who}", "", m["content"], ""]
    st.download_button(
        "📥 导出本会话为 Markdown",
        data="\n".join(_md_lines),
        file_name=f"{st.session_state.conversations[st.session_state.current_conv_id]['title'] or '会话'}.md",
        mime="text/markdown",
        use_container_width=True,
    )

    # 唤醒状态优先显示"被唤醒"，否则按时间段状态机显示
    # 状态卡随角色切换：紫悦用 states/ 专属状态图；其他角色用各自的 idle sprite。
    _is_twilight = (_current_char_key == "twilight")
    if _is_twilight:
        if st.session_state.awake:
            state_info = STATE_MAP["magic"]
            state_label = "✨ 被唤醒了，正在听你说"
        else:
            current_state = get_current_state()
            state_info = STATE_MAP[current_state]
            state_label = f"{state_info['emoji']} {state_info['name']}"
        img_path = Path(state_info["img"])
        _state_img_src = None
        if img_path.exists() and img_path.suffix.lower() == ".png":
            _state_img_src = f"data:image/png;base64,{_img_to_base64(img_path)}"
    else:
        # 非紫悦：用当前角色的 idle sprite 作状态图，状态文字随是否唤醒变化
        _sp = Path(__file__).parent / "my_little_pony" / "pony" / "dp" / _current_char_key / f"{_current_char_key}_idle.gif"
        _state_img_src = None
        if _sp.exists():
            _state_img_src = f"data:image/gif;base64,{_img_to_base64(_sp)}"
        state_label = "✨ 被唤醒了，正在听你说" if st.session_state.awake else "💤 待机中"

    if _state_img_src:
        st.markdown(
            f'<div class="twilight-card">'
            f'<div class="twilight-card-label">📍 {_current_char["name"]}状态：{state_label}</div>'
            f'<img src="{_state_img_src}" class="twilight-card-img" />'
            f'</div>',
            unsafe_allow_html=True,
        )

    
    with st.expander(f"ℹ️ 关于{_current_char['name']}"):
        st.write(f"{_current_char['name']}（{_current_char['caption']}）。" + _current_char["about"])

    # ===== ⭐ 魔法书签（收藏的 Q&A） =====
    with st.expander(f"⭐ 魔法书签（{len(st.session_state.favorites)}）"):
        if not st.session_state.favorites:
            st.caption("还没有收藏。在最新回复旁点「⭐ 收藏」把它存进来。")
        for _fi, _fav in enumerate(reversed(st.session_state.favorites)):
            _real_i = len(st.session_state.favorites) - 1 - _fi
            st.markdown(f"**Q：**{_fav['q'][:50]}")
            st.caption(f"来自「{_fav['conv_title']}」")
            if st.button("删除", key=f"fav_del_{_real_i}"):
                st.session_state.favorites.pop(_real_i)
                _save_favorites()
                st.rerun()
        if st.session_state.favorites:
            _fav_md = "\n\n".join(
                f"## Q：{f['q']}\n\n### A\n\n{f['a']}\n\n（来自「{f['conv_title']}」）"
                for f in st.session_state.favorites
            )
            st.download_button(
                "📥 导出全部收藏为题库",
                data=_fav_md,
                file_name="魔法书签题库.md",
                mime="text/markdown",
                use_container_width=True,
            )

    # ===== 碧琪的小情报 =====
    st.divider()
    _pinkie_path = Path(__file__).parent / "my_little_pony" / "pinkie" / "pinkie.png"
    if _pinkie_path.exists():
        _pinkie_b64 = _img_to_base64(_pinkie_path)
        st.markdown(
            f'<div class="pinkie-wrap">'
            f'<img src="data:image/png;base64,{_pinkie_b64}" class="pinkie-img" />'
            f'</div>',
            unsafe_allow_html=True,
        )
    with st.popover("🎈 碧琪的小情报"):
        st.markdown(f"**💰 当前会话**：{st.session_state.req_count} 次请求 · {st.session_state.total_tokens} tokens")
        # 费用粗估：deepseek-flash 官方价 输入¥2/百万tokens、输出¥8/百万tokens，
        # 无分段明细时按均值 ¥5/百万tokens 估算，仅供参考
        _cost = st.session_state.total_tokens * 5 / 1_000_000
        st.markdown(f"**💸 费用粗估**：约 ¥{_cost:.4f}（按¥5/百万tokens均值）")
        st.markdown(f"**📝 会话总数**：{len(st.session_state.conversations)} 个")
        st.markdown(f"**🎯 紫悦状态**：{'✨ 被唤醒' if st.session_state.awake else '📖 待机'}")