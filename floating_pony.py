# -*- coding: utf-8 -*-
"""浮动小马组件：Desktop Ponies 六角色 sprite + 状态动画 + 窗体内自动走动。

用法：
    from floating_pony import inject_floating_pony, pony_state
    inject_floating_pony(st, char_key, char_name)   # 注入浮动小马（幂等，可跨 rerun）
    pony_state(st, "think")                          # 生成中（dp 无思考图，保持当前帧）
    pony_state(st, "idle")                           # 生成结束恢复站立/漫步

实现要点：
    - st.markdown(unsafe_allow_html=True) 里的 <script> 不会被浏览器执行（React 经
      innerHTML 渲染脚本是“非可执行”的），因此改用 st.components.v1.html：在 srcdoc
      同源 iframe 中执行一段注入脚本，用 window.parent.document 把像素小马与行为
      脚本挂到父页面（position:fixed 才能铺满整个窗口）。
    - 打包兼容：素材路径走 _base_dir()（PyInstaller 下优先 sys._MEIPASS）；base64 用
      模块级缓存只算一次；注入脚本按 data-char 幂等，重复 rerun 不重复绑定。
"""
import base64
import json
import sys
import time
from pathlib import Path

# path(str) -> data URI；进程内只编码一次（Streamlit rerun 复用同一模块实例）
_B64_CACHE = {}


def _base_dir() -> Path:
    """素材根目录：PyInstaller 打包后资源解压在 sys._MEIPASS，否则在源码目录。"""
    if getattr(sys, "_MEIPASS", None):
        return Path(sys._MEIPASS)
    return Path(__file__).parent


_BASE = _base_dir()
_PONY_DIR = _BASE / "my_little_pony" / "pony"
_PIXEL_DIR = _PONY_DIR / "像素"

# 紫悦：像素素材（历史保留，不再被 _resolve_state 引用；统一改用 DP_ANIM 的 dp sprite）
_TWILIGHT_PIXEL = {
    "idle": "pixel_twilight_idle.gif",        # 站立
    "walk": "pixel_twilight_walk.gif",        # 行走
    "run": "pixel_twilight_run.gif",          # 奔跑
    "think": "pixel_twilight_think.gif",      # 趴着看书（思考态）
    "happy": "pixel_twilight_happy.gif",      # 张翅发光（开心）
    "sleep": "pixel_twilight_sleep.gif",      # 趴卧休息
    "jump": "pixel_twilight_jump.gif",        # 跳跃
    "ascended": "pixel_twilight_ascended.png",  # 天角兽特殊态
}

# 其余 5 角色回退小图（历史保留，不再被 _resolve_state 引用；全部 <1MB，排除 angry/thinking 等大 gif）
_FALLBACK_IDLE = {
    "pinkie": "music.gif",
    "rainbow": "yunbao.gif",
    "fluttershy": "flutterflyshy.gif",
    "rarity": "warm.png",
    "applejack": "stand.png",
}
_FALLBACK_SMALL = {
    "walk": "jump_around.gif",
    "think": "think.webp",
    "happy": "happy.webp",
}

# Desktop Ponies 六角色 sprite（my_little_pony/pony/dp/<角色>/<角色>_{idle,walk,run}.gif）
# 统一用作浮动小马素材；无 run 的角色 run 回退 walk。路径均相对 _DP_DIR。
_DP_DIR = _PONY_DIR / "dp"
DP_ANIM = {
    "twilight": {
        "idle": "twilight/twilight_idle.gif",
        "walk": "twilight/twilight_walk.gif",
        "run": "twilight/twilight_run.gif",
    },
    "pinkie": {
        "idle": "pinkie/pinkie_idle.gif",
        "walk": "pinkie/pinkie_walk.gif",
        "run": "pinkie/pinkie_walk.gif",  # 无 run → walk
    },
    "rainbow": {
        "idle": "rainbow/rainbow_idle.gif",
        "walk": "rainbow/rainbow_walk.gif",
        "run": "rainbow/rainbow_walk.gif",  # 无 run → walk
    },
    "fluttershy": {
        "idle": "fluttershy/fluttershy_idle.gif",
        "walk": "fluttershy/fluttershy_walk.gif",
        "run": "fluttershy/fluttershy_run.gif",
    },
    "rarity": {
        "idle": "rarity/rarity_idle.gif",
        "walk": "rarity/rarity_walk.gif",
        "run": "rarity/rarity_walk.gif",  # 无 run → walk
    },
    "applejack": {
        "idle": "applejack/applejack_idle.gif",
        "walk": "applejack/applejack_walk.gif",
        "run": "applejack/applejack_run.gif",
    },
}


def _b64(path: Path):
    key = str(path)
    if key in _B64_CACHE:
        return _B64_CACHE[key]
    if not path.exists():
        _B64_CACHE[key] = None
        return None
    data = base64.b64encode(path.read_bytes()).decode()
    ext = path.suffix.lower().lstrip(".")
    mime = {"webp": "image/webp", "gif": "image/gif"}.get(ext, "image/png")
    uri = f"data:{mime};base64,{data}"
    _B64_CACHE[key] = uri
    return uri


def _resolve_state(char_key: str, state: str):
    """返回该角色该状态的 data URI（dp sprite）；无素材返回 None（由调用方占位，不报错）。

    dp 素材仅 idle/walk/run 三帧：其余状态（think/happy/sleep 等）回退 idle；
    无 run 的角色 run 已在 DP_ANIM 中回退 walk。
    """
    anim = DP_ANIM.get(char_key)
    if not anim:
        return None
    fname = anim.get(state) or anim.get("idle")
    return _b64(_DP_DIR / fname)


# 注入到父页面 <head> 的样式
_CSS = """
#pony-float {
  position: fixed; left: 60px; bottom: 70px; z-index: 999990;
  width: 120px; cursor: grab; user-select: none;
  transform: scale(1);
  transition: filter .2s, transform .18s; touch-action: none;
}
#pony-float.dragging { cursor: grabbing; transform: scale(1.06); filter: drop-shadow(0 6px 14px rgba(123,45,142,.35)); }
#pony-float img {
  width: 100%; height: auto; display: block; pointer-events: none;
  filter: drop-shadow(0 4px 10px rgba(123,45,142,.22));
}
#pony-float.pixel img { image-rendering: pixelated; image-rendering: crisp-edges; }
#pony-bubble {
  position: absolute; bottom: 100%; left: 50%; transform: translateX(-50%);
  background: #fff; color: #4A1B5C; border: 1px solid #D9C7EF; border-radius: 12px;
  padding: 3px 9px; font-size: 12px; white-space: nowrap; margin-bottom: 6px;
  box-shadow: 0 2px 8px rgba(123,45,142,.15); opacity: 0; transition: opacity .25s;
  pointer-events: none;
}
#pony-float:hover #pony-bubble { opacity: 1; }
/* idle 待机时 ponyBob 动画会覆盖 img 内联的 scaleX 翻转（animation 优先级 > inline transform），
   所以待机小马不显示左右翻转——这是预期行为（待机保持原朝向），勿当 bug 改。 */
@keyframes ponyBob { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-5px); } }
#pony-float.bobbing img { animation: ponyBob 1.4s ease-in-out infinite; }
"""

# 行为脚本（在父页面执行；通过 createElement('script') 注入才会运行）
_BEHAVIOR_JS = """
(function() {
  const IMG = __IMGS__;
  const el = document.getElementById('pony-float');
  const img = document.getElementById('pony-img');
  if (!el || !img) return;
  const SIZE = __SIZE__;
  // 左侧栏宽度（Streamlit 侧栏约 300–340px）；小马不进入侧栏区域，避免被遮挡
  const SIDEBAR_W = 340;

  // 切角色会新建小马并重跑本脚本：先停掉上一只的循环，再绑定当前元素
  if (window.__ponyStop) { try { window.__ponyStop(); } catch (e) {} }

  let state = '__START__';
  let running = true;
  const setState = (s) => {
    if (!running || !IMG[s] || state === s) return;
    state = s;
    img.src = IMG[s];
    el.classList.toggle('bobbing', s === 'idle');
  };
  window.ponySetState = setState;

  let x = parseFloat(localStorage.getItem('ponyX'));
  let y = parseFloat(localStorage.getItem('ponyY'));
  if (isNaN(x) || isNaN(y)) { x = SIDEBAR_W + 40; y = window.innerHeight - 200; }
  const clampX = (v) => Math.max(SIDEBAR_W, Math.min(window.innerWidth - SIZE, v));
  const clampY = (v) => Math.max(0, Math.min(window.innerHeight - SIZE, v));
  const place = (px, py) => {
    x = clampX(px); y = clampY(py);
    el.style.left = x + 'px'; el.style.top = y + 'px'; el.style.bottom = 'auto';
    // 朝向：素材默认朝左(头左尾右)。向右移动(faceX>0)时才水平翻转，避免“倒着跑”。
    // 用元素属性 faceX，避免在 place 定义处引用尚未声明的 let vx（TDZ）。
    // （注：idle 待机时 .bobbing 的 ponyBob 动画会覆盖此 scaleX，待机不显示翻转，属预期，勿当 bug。）
    const _img = document.getElementById('pony-img');
    if (_img) _img.style.transform = (el._faceX > 0) ? 'scaleX(-1)' : 'scaleX(1)';
  };
  place(x, y);

  let dragging = false, dx = 0, dy = 0, moved = false;
  let vx = 0, vy = 0, walking = false;
  const SPEED = 42;  // px/s，缓慢走动
  const busy = () => state === 'think' || state === 'happy' || state === 'sleep';

  const startWalk = () => {
    if (busy()) return;
    const ang = Math.random() * Math.PI * 2;
    vx = Math.cos(ang) * SPEED;
    vy = Math.sin(ang) * SPEED;
    walking = true;
    setState('walk');
  };
  const stopWalk = () => {
    walking = false; vx = vy = 0;
    if (state === 'walk') setState('idle');
  };

  el.addEventListener('pointerdown', (e) => {
    dragging = true; moved = false; el.classList.add('dragging');
    walking = false; vx = vy = 0; setState('idle');
    const r = el.getBoundingClientRect();
    dx = e.clientX - r.left; dy = e.clientY - r.top;
    try { el.setPointerCapture(e.pointerId); } catch (err) {}
  });
  el.addEventListener('pointermove', (e) => {
    if (!dragging) return;
    moved = true;
    place(e.clientX - dx, e.clientY - dy);
  });
  el.addEventListener('pointerup', (e) => {
    dragging = false; el.classList.remove('dragging');
    localStorage.setItem('ponyX', x); localStorage.setItem('ponyY', y);
    try { el.releasePointerCapture(e.pointerId); } catch (err) {}
    startWalk();
  });
  el.addEventListener('click', () => {
    if (moved) return;
    setState('happy');
    setTimeout(() => setState('idle'), 1400);
  });

  let last = performance.now();
  let nextToggle = performance.now() + 2500;
  const loop = (now) => {
    if (!running) return;
    const dt = Math.min(0.1, (now - last) / 1000);
    last = now;
    if (!dragging) {
      if (busy()) {
        if (walking) stopWalk();
      } else if (walking) {
        x += vx * dt; y += vy * dt;
        let bounced = false;
        if (x <= SIDEBAR_W) { x = SIDEBAR_W; vx = Math.abs(vx); bounced = true; }
        else if (x >= window.innerWidth - SIZE) { x = window.innerWidth - SIZE; vx = -Math.abs(vx); bounced = true; }
        if (y <= 0) { y = 0; vy = Math.abs(vy); bounced = true; }
        else if (y >= window.innerHeight - SIZE) { y = window.innerHeight - SIZE; vy = -Math.abs(vy); bounced = true; }
        el._faceX = vx;  // 记录水平方向，供 place() 决定是否翻转
        place(x, y);
        if (bounced) { localStorage.setItem('ponyX', x); localStorage.setItem('ponyY', y); }
      }
      if (now > nextToggle) {
        if (walking) { stopWalk(); nextToggle = now + 2500 + Math.random() * 5000; }
        else { startWalk(); nextToggle = now + 6000 + Math.random() * 8000; }
      }
    }
    requestAnimationFrame(loop);
  };
  requestAnimationFrame(loop);
  window.__ponyStop = () => { running = false; };
  setState('__START__');
})();
"""

# 注入脚本：在 components 同源 iframe 中运行，把样式/容器/行为脚本挂到父页面。
# 按 data-char 幂等：同角色 rerun 跳过；切角色则移除旧的重新注入。
_INJECTOR_JS = """
(function() {
  var d = window.parent && window.parent.document;
  if (!d) return;
  var existing = d.getElementById('pony-float');
  if (existing && existing.getAttribute('data-char') === '__CHAR__') return;
  if (existing) existing.remove();
  var st = d.createElement('style');
  st.textContent = __CSS__;
  d.head.appendChild(st);
  var h = d.createElement('div');
  h.id = 'pony-float';
  h.className = 'bobbing __PIXEL_CLS__';
  h.setAttribute('data-char', '__CHAR__');
  h.innerHTML = __INNER__;
  d.body.appendChild(h);
  var s = d.createElement('script');
  s.textContent = __BEHAVIOR__;
  d.body.appendChild(s);
})();
"""


def inject_floating_pony(st, char_key: str, char_name: str, is_thinking: bool = False):
    """把浮动小马注入页面（每次 rerun 调用一次；注入脚本幂等）。"""
    import streamlit.components.v1 as components

    state_names = ["idle", "walk", "run"]
    pixel = False

    imgs = {}
    for s in state_names:
        uri = _resolve_state(char_key, s)
        if uri:
            imgs[s] = uri

    if not imgs.get("idle"):
        # 无任何素材：占位提示，不报错
        st.markdown(
            '<div style="position:fixed;right:20px;bottom:20px;z-index:999990;'
            'background:#fff;border:1px solid #D9C7EF;border-radius:12px;padding:6px 10px;'
            'color:#4A1B5C;font-size:12px;box-shadow:0 2px 8px rgba(123,45,142,.15);">'
            f'🐴 {char_name}（暂无动画素材）</div>',
            unsafe_allow_html=True,
        )
        return

    start_state = "think" if is_thinking else "idle"
    size = 120
    inner = (
        f'<div id="pony-bubble">{char_name} · 拖着我散步</div>'
        f'<img id="pony-img" src="{imgs["idle"]}" alt="{char_name}">'
    )
    behavior = (
        _BEHAVIOR_JS
        .replace("__IMGS__", json.dumps(imgs))
        .replace("__START__", start_state)
        .replace("__SIZE__", str(size))
    )
    injector = (
        _INJECTOR_JS
        .replace("__CHAR__", char_key)
        .replace("__PIXEL_CLS__", "pixel" if pixel else "")
        .replace("__CSS__", json.dumps(_CSS))
        .replace("__INNER__", json.dumps(inner))
        .replace("__BEHAVIOR__", json.dumps(behavior))
    )
    # 注意：streamlit 1.64 的 components.html 不支持 key 参数（传了会 TypeError 导致小马消失）
    # 幂等由 iframe 内脚本按 data-char 自行判断
    components.html(f"<script>{injector}</script>", height=0)


def pony_state(st, state: str):
    """触发父页面小马切换到指定状态（think/idle/...）。"""
    import streamlit.components.v1 as components

    nonce = str(time.time_ns())
    components.html(
        f"<script>/*{nonce}*/try{{var w=window.parent;"
        f"if(w&&w.ponySetState)w.ponySetState({json.dumps(state)});}}catch(e){{}}</script>",
        height=0,
    )
