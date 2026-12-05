# 知识库目录说明

本仓库**不随包分发知识库正文**（`content.txt` 与 `content_index.pkl`），原因有两点：

1. **上游许可**：学科库来自第三方开源笔记，均为 CC BY-NC-SA 4.0 一类非商业许可（见下表）。把切块后的正文再分发，等于二次分发他人作品，责任与许可由再分发者承担。
2. **体积**：12 个目录库切块后索引合计约 8.1 MB，属于可再生成的派生产物，不必进版本库（`.gitignore` 已排除 `*.pkl`）。

## 自建知识库步骤

```bat
:: 1) 把原始 markdown 放进 knowledge\<库名>\_raw\
:: 2) 合并为 content.txt（自动过滤锚点目录行，按 "=== 文件名 ===" 记录来源）
python _merge_md.py <库名>
:: 3) 构建索引（首次会联网下载嵌入模型到 .fastembed_cache/，约 90MB）
python -c "import rag; print(rag.build_index(r'knowledge\<库名>\content.txt', r'knowledge\<库名>\content_index.pkl'))"
```

`app.py` 会自动扫描 `knowledge/` 下所有含 `content.txt` 或索引的目录，新增科目**无需改代码**。侧边栏可勾选启用哪些库。

## 本项目实际使用的库与来源（论文口径）

| 库名 | 文本块数 | 来源 | 许可 |
|---|---|---|---|
| lang_java | 791 | CyC2018/CS-Notes | CC BY-NC-SA 4.0 |
| cs_data_structure | 698 | hello-algo（krahets） | 以仓库当前声明为准 |
| cs_database | 428 | CyC2018/CS-Notes | CC BY-NC-SA 4.0 |
| cs_network | 377 | CyC2018/CS-Notes | CC BY-NC-SA 4.0 |
| computer_organization | 300 | Destinnnnn/Note | 见原仓库 |
| cs_os | 214 | CyC2018/CS-Notes + 自编「文件系统/文件管理」章 | 混合 |
| fashion / pets / cooking / fitness | 73 / 71 / 69 / 67 | 自行整理（各 12 篇，含免责声明） | 本项目 |
| discrete_math / compiler | 57 / 46 | 自行整理（经典教材知识点笔记） | 本项目 |
| **合计（12 目录库）** | **3191** | | |
| deepseek_api（单文件库） | 9 | DeepSeek 官方文档摘录 | 见官方条款 |

12 库合计 **3191** 个文本块（`python check_stats.py` 可复跑核验）。教材 PDF 一律**不收录**（版权）。

## 复现评测所需的最小库

只想跑 `eval/run_eval.py` 的话，需要 `cs_os`、`cs_network`、`cs_database` 三个库；跑广度抽检（`eval/run_eval_extra.py`）需要上表全部 12 库。
