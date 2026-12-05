# -*- coding: utf-8 -*-
"""补充库检索命中自检（不调用 LLM，纯本地检索）。
对 questions_extra.json 每题，在对应库上跑 retrieve(k=5)，报告 top1/top3 分数，
并做【关键词命中判定】：参考答案里抽 1-2 个核心词，看是否出现在检索到的 chunk 里。
目的：证明补充库内容是真实可检索的（不是空壳/答非所问）。
"""
import json, sys, os
from pathlib import Path

ROOT = Path(r"D:\Friendship_Castle")
sys.path.insert(0, str(ROOT))
os.environ["NO_PROXY"] = ""
os.environ["no_proxy"] = ""
from rag import load_index, retrieve

EVAL = ROOT / "eval"
qs = json.load(open(EVAL / "questions_extra.json", encoding="utf-8"))
indexes = {}
base = ROOT / "knowledge"
for pkl in base.glob("*/content_index.pkl"):
    lib = pkl.parent.name
    indexes[lib] = load_index(str(pkl))

rows = []
for q in qs:
    kb = q["course"]
    if kb not in indexes:
        rows.append((q["id"], kb, "NO_INDEX", None, False)); continue
    hits = retrieve(q["q"], indexes[kb], k=5)
    top1 = hits[0][1] if hits else 0.0
    top3 = [h[1] for h in hits[:3]]
    # 关键词命中：从 ref 抽词，剔除停用词，看检索文本是否含
    joined = "".join(h[0] for h in hits[:3])
    # 简单取 ref 中的中文 2-4 字片段若干，命中其一即算相关
    ref = q["ref"]
    kws = [w for w in ["复杂度", "LIFO", "FIFO", "哈希", "冲突", "字节流", "字符流",
                       "线程", "synchronized", "Lock", "存储程序", "冯·诺依曼", "存储层次",
                       "指令周期", "词法", "语法", "语义", "目标代码", "NFA", "DFA",
                       "命题", "真值", "重言式", "矛盾式", "等价关系", "对称", "传递",
                       "鸡蛋", "番茄", "保鲜", "冷藏", "版型", "体型", "面试", "色彩",
                       "热身", "热量", "减脂", "力量训练", "拉伸", "巧克力", "猫粮", "就医"] if w in ref]
    hit_kw = any(w in joined for w in kws) if kws else None
    rows.append((q["id"], kb, round(top1, 3), top3, hit_kw))

print(f"{'ID':8} {'KB':20} {'top1':>6} {'命中':>5}")
ok = 0
for rid, kb, t1, t3, hk in rows:
    print(f"{rid:8} {kb:20} {str(t1):>6} {str(hk):>5}")
    if hk: ok += 1
print(f"\n关键词命中 {ok}/{len(rows)}")
# 平均 top1
t1s = [r[2] for r in rows if isinstance(r[2], float)]
print("平均 top1 分数:", round(sum(t1s)/len(t1s), 3) if t1s else "-")
json.dump(rows, open(EVAL / "_extra_hits.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("明细写入 eval/_extra_hits.json")
