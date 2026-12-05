# 紫悦 RAG 智能体

一个基于 **Streamlit + Grok（xAI API）** 的「RAG 学科知识问答智能体」，模型接入走 OpenAI 兼容协议，可在 Grok / DeepSeek / OpenAI / 通义 / 智谱 / Ollama 等厂商间一键切换。它能基于本地课程知识库做检索增强问答，也能切换成不同领域角色聊天。

核心能力：
- **课程知识问答**：数据结构、操作系统、计算机网络、数据库、Java、DeepSeek API 文档等多个知识库（各库正文需自行构建，见 `knowledge/README.md`）
- **按课程自动路由**：提问后先判断属于哪门课，只检索对应知识库（也可在侧边栏切「全部启用库」手动兜底）
- **混合检索**：余弦候选池 30 → BM25 字符二元组融合（α=0.65）→ MMR 去冗余（λ=0.7）→ 首项锁定余弦最高分，保住 0.55 注入阈值语义
- **引用溯源**：回答下方可展开查看「库名 · 来源文件 · 相似度」，定位到文件级
- **会话持久化**：对话、角色、当前会话自动存到本地 JSON，刷新/重启不丢
- **多厂商可插拔**：默认走 Grok（`https://api.x.ai/v1`），也可切 DeepSeek / OpenAI / 通义千问兼容模式 / 智谱 GLM / 本地 Ollama / 自定义 base_url，无需改主流程

> 说明：本仓库为**代码展示版**，不含论文全稿、内部协作文档、知识库正文与角色图片素材（版权原因，见文末「许可」）。角色外壳在缺图时自动回退为 emoji，不影响问答主流程。

---

## 一、环境要求

- Windows 10 / 11
- Python **3.9+**（推荐 3.12，本项目在 3.12.14 验证）
- 已安装依赖（见 `requirements.txt`）
- 能访问所选模型厂商 API（默认 Grok，需自备 xAI API Key；也可切其他厂商）
- 嵌入模型缓存 `.fastembed_cache/`（约 90MB，随项目附带，**离线可用**）

安装依赖：

```bat
pip install -r requirements.txt
```

---

## 二、如何启动

### 方式一：双击 `启动.bat`（推荐给非开发者）

双击项目根目录下的 **`启动.bat`**，它会自动：

1. 选择 Python 解释器（优先 `D:\Miniconda3\python.exe`，否则用 PATH 里的 `python`）
2. 调用 `check_env.py` 自检：依赖是否齐全、`.env` 三个键是否存在、`knowledge/` 是否有索引
3. 自检通过后启动 Streamlit，并提示浏览器地址

看到控制台提示后，浏览器打开 **http://localhost:8501**（若被占用会自动换到 8502 等，看控制台输出的实际地址）。关闭黑窗口或按 `Ctrl+C` 停止服务。

### 方式二：命令行手动启动

```bat
cd /d D:\Friendship_Castle
python -m streamlit run app.py
```

### 环境自检（可单独运行）

```bat
python check_env.py
```

逐项打印 `[OK] / [WARN] / [FAIL]`。出现 `[FAIL]` 会以非零退出码结束，先按提示修复再启动。

---

## 三、首次运行注意

1. **`.env` 配置密钥**（在项目根目录新建 `.env`，已被 `.gitignore` 排除，切勿提交）。默认用 Grok：

   ```ini
   DEEPSEEK_API_KEY=xai-你的xAI密钥
   DEEPSEEK_BASE_URL=https://api.x.ai/v1
   DEEPSEEK_MODEL=grok-4.7
   ```

   > 变量名前缀沿用 `DEEPSEEK_*` 以兼容旧代码，实际可填任意 OpenAI 兼容厂商。换厂商只需改 `BASE_URL` 与 `MODEL`：例如 DeepSeek（`https://api.deepseek.com` / `deepseek-chat`）、OpenAI（`https://api.openai.com/v1` / `gpt-4o-mini`）。也可完全不动 `.env`，直接在页面侧边栏「模型配置」里选厂商、填 Key（写入本地 `user_config.json`，同样不入库）。

2. **嵌入模型已缓存**：`.fastembed_cache/` 内已下载 `BAAI/bge-small-zh-v1.5`，**无需联网即可检索**。
   - 若该目录缺失，首次运行会自动联网下载；下载失败见下方「常见问题」。

3. **知识库索引**：`knowledge/` 下已有各库 `content_index.pkl`。缺索引时首次启动会自动为已有 `content.txt` 构建（较慢），请耐心等待。

---

## 四、常见问题（FAQ）

**Q：报 `WinError 10054`（连接被重置）或模型下载失败？**
A：是访问 HuggingFace 被阻断，换国内镜像即可。启动前在同一个命令行窗口执行：

```bat
set HF_ENDPOINT=https://hf-mirror.com
```

再启动应用。想永久生效，可把 `HF_ENDPOINT=https://hf-mirror.com` 加到「系统环境变量」中。

**Q：提示「缺少依赖 xxx」？**
A：运行 `pip install -r requirements.txt` 重新安装。

**Q：端口 8501 被占用？**
A：Streamlit 会自动改用 8502、8503……，看黑色控制台里打印的实际地址即可。

**Q：控制台中文乱码？**
A：`启动.bat` 已执行 `chcp 65001`（UTF-8）。若手动开终端，请先用 `chcp 65001`。

**Q：回答没有引用来源？**
A：说明该问题未命中任何知识库（相似度低于阈值），属正常回退；生活类闲聊本就不走知识库。

---

## 五、如何扩充知识库

已有空壳目录（如 `electronics/`、`lang_cpp/` 等）或新建一个课程库，按以下四步：

1. **放素材**：在 `knowledge/<课程名>/_raw/` 下放入 Markdown 文件（可多级子目录）。
2. **合并为单一文本**：

   ```bat
   python _merge_md.py <课程名>
   ```

   会生成 `knowledge/<课程名>/content.txt`（自动去除图片、HTML、锚点导航等噪声）。

3. **构建向量索引**：

   ```bat
   python -c "from rag import build_index; print(build_index('knowledge/<课程名>/content.txt','knowledge/<课程名>/content_index.pkl'))"
   ```

4. **重启应用**：`_get_knowledge_indexes()` 会自动扫描 `knowledge/` 下所有含 `content.txt` 或索引的目录，**新增科目无需改代码**，重启后侧边栏即出现该库开关。

> 提示：各库切块策略要求最短 chunk ≥ 50 字；素材建议带 `##/###` 二级标题，切块与检索效果更好。

---

## 六、六个角色的领域分工

侧边栏「选择小马」可切换角色；切换只替换人设，**保留当前对话历史**。每个角色都带安全边界，不越界给医疗/心理等专业建议。

| 角色 | 领域分工 | 专属知识库 | 安全边界 |
|---|---|---|---|
| 🦄 紫悦 | 学科知识导师：计算机课程问答、RAG 检索主线 | 学科库（8 门，自动判课程） | 技术内容必须真实，不编造 API/参数 |
| 🎈 碧琪 | 闲聊解压 / 情绪充电 / 派对策划 | 无（不检索，纯聊天） | 非心理医生，严重情绪问题建议求助专业 |
| ⚡ 云宝 | 运动健身：训练计划、技巧、损伤预防 | `fitness` | 不替代医生/教练，伤病先就医 |
| 🍎 苹果嘉儿 | 美食烹饪：菜谱、食材搭配、备餐 | `cooking` | 过敏/疾病饮食/婴幼儿喂养咨询医生或营养师 |
| 💎 珍奇 | 穿搭时尚：场合着装、色彩、扬长避短 | `fashion` | 不贬低体型、不硬推昂贵品牌 |
| 🦋 柔柔 | 宠物照料 / 情绪陪伴 | `pets` | 非兽医/心理医生，异常症状建议就医 |

> **检索范围随角色自动限定**：切到云宝只查健身库、苹果嘉儿只查美食库、珍奇只查穿搭库、柔柔只查宠物库；紫悦自动判学科（数据结构/OS/网络/数据库/Java），且不会串到生活库；碧琪纯聊天不检索。若某角色专属库未启用，会自动回退到学科库并提示。

---

## 七、目录结构

```text
D:\Friendship_Castle\
├── 启动.bat              # 一键启动（双击运行）
├── README.md             # 本使用说明
├── requirements.txt      # 依赖清单
├── check_env.py          # 环境自检（启动.bat 会调用）
├── app.py                # 主程序：Streamlit UI + 对话 + RAG + 多会话
├── rag.py                # 检索模块：切块 / 建索引 / 检索（函数签名固定，勿改）
├── _merge_md.py          # 把 _raw/*.md 合并为 content.txt
├── .env                  # API 密钥配置（自建，勿提交）
├── assets\
│   └── style.css         # 全部界面样式
├── knowledge\            # 知识库根目录
│   ├── cs_data_structure\   # 数据结构
│   ├── cs_os\               # 操作系统
│   ├── cs_network\          # 计算机网络
│   ├── cs_database\         # 数据库
│   ├── lang_java\           # Java
│   ├── deepseek_index.pkl   # DeepSeek API 官方文档库索引
│   ├── fitness\             # 【生活】健身（云宝专属）
│   ├── cooking\             # 【生活】美食烹饪（苹果嘉儿专属）
│   ├── fashion\             # 【生活】穿搭时尚（珍奇专属）
│   └── pets\                # 【生活】宠物照料（柔柔专属）
├── eval\                 # 评测：题库 / 脚本 / 结果 / 答案
├── knowledge\            # 知识库根目录（正文需自行构建，仅含 README）
├── conversations.json    # 本地会话（运行时生成，勿提交）
└── favorites.json        # 本地收藏（运行时生成，勿提交）
```

> 角色素材目录 `my_little_pony/`（头像 / 状态图 / 动图）**不随本仓库分发**，原因见「许可」一节；缺失时代码自动回退为 emoji 头像，问答功能不受影响。想恢复完整角色外观，请自备素材放入 `my_little_pony/` 对应子目录（`avatars/`、`states/`、`pony/`、`pinkie/`）。

---

## 八、数据与隐私

- `conversations.json` / `favorites.json` / `.env` / `knowledge/*/_raw/` / `.fastembed_cache/` 均已在 `.gitignore` 中排除，**不会进入版本库**。
- 对话内容仅保存在本机，除调用所选模型厂商 API（默认 Grok / xAI）生成回答外不会外传。
- `user_config.json`（用户自填 API Key，明文）同样已被排除；分发/发布前请确认本机该文件未随包流出。

---

## 九、开源与许可

本仓库为本科毕业设计作品，**代码与论文文档的许可另行确定**（当前未附 LICENSE，默认保留所有权利）。

需要特别说明的是知识库素材的许可分层，整仓不能简单套用单一开源许可：

| 内容 | 来源 | 许可 |
|---|---|---|
| `knowledge/cs_data_structure` | [hello-algo](https://github.com/krahets/hello-algo) | 以仓库当前声明为准（CC BY-NC-SA 4.0 / MIT 待核实） |
| `knowledge/{cs_os,cs_network,cs_database,lang_java}` | [CS-Notes](https://github.com/CyC2018/CS-Notes) | CC BY-NC-SA 4.0（非商业） |
| `knowledge/computer_organization` | Destinnnnn/Note | 待核实 |
| `knowledge/{discrete_math,compiler,fashion,pets,cooking,fitness}` | 自行整理 | 随本项目 |
| 教材 PDF | — | **不收录**（版权原因） |

因此：**非商业使用**为前提；如需商用或再分发知识库内容，请自行联系上述上游仓库作者。

### 角色素材

原项目使用的角色头像/状态/动画素材来自《小马宝莉》同人资源（Desktop Ponies 等），许可为 CC BY-NC-SA 3.0，版权归原作者。**为遵守该许可（禁止无署名再分发 + 非商业），本公开仓库不包含这些图片**，代码在缺图时自动回退 emoji。如需完整外观，请自行获取素材并保留原作者署名，勿用于商业用途。

