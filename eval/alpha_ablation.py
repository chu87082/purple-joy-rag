# -*- coding: utf-8 -*-
"""α 三值最小消融：融合权重 _FUSED_ALPHA ∈ {0.5, 0.65, 0.8}。
在 12 题难题集上测检索层指标（不调用 LLM，快且无噪声）：
- top1 平均相似度
- 目标命中：参考答案关键片段是否出现在 top3 检索结果里（粗判，字符级）
- top5 检索耗时
用于论文"为什么 α=0.65"的敏感性佐证。
"""
import os, sys, json, time, re
sys.path.insert(0, r"D:\Friendship_Castle")
os.environ["NO_PROXY"] = ""; os.environ["no_proxy"] = ""
import rag
from rag import load_index

base = r"D:\Friendship_Castle\knowledge"
qs = json.load(open(r"D:\Friendship_Castle\eval\questions_hard.json", encoding="utf-8"))

indexes = {}
for pkl in __import__("glob").glob(os.path.join(base, "*", "content_index.pkl")):
    indexes[os.path.basename(os.path.dirname(pkl))] = load_index(pkl)


def coverage_keywords(ref):
    """从参考答案抽 2-4 字中文片段若干，作为"是否检索到相关内容"的粗判词。"""
    # 去掉标点，取长度>=2 的词块
    segs = re.findall(r"[\u4e00-\u9fa5]{2,6}", ref)
    # 取前若干较独特的
    return segs[:8]


def run(alpha):
    rag._FUSED_ALPHA = alpha
    top1s, hits_cov, times = [], 0, []
    for q in qs:
        idx = indexes.get(q["course"])
        if not idx:
            continue
        t0 = time.time()
        res = rag.retrieve(q["q"], idx, k=5)
        times.append((time.time() - t0) * 1000)
        if not res:
            continue
        top1s.append(res[0][1])
        joined = "".join(c for c, s in res[:3])
        kws = coverage_keywords(q["ref"])
        # 命中：top3 里覆盖了至少 1 个参考词的占比（宽松）
        cov = sum(1 for w in kws if w in joined)
        if kws and cov >= max(1, len(kws) // 3):
            hits_cov += 1
    n = len(qs)
    return {
        "alpha": alpha,
        "top1_avg": round(sum(top1s) / len(top1s), 4) if top1s else 0,
        "coverage%": round(100 * hits_cov / n, 1) if n else 0,
        "avg_ms": round(sum(times) / len(times), 1) if times else 0,
    }


print(f"难题集 {len(qs)} 题，α 消融：")
rows = []
for a in (0.5, 0.65, 0.8):
    r = run(a)
    rows.append(r)
    print(f"  α={a}: top1_avg={r['top1_avg']} 覆盖%={r['coverage%']} 耗时={r['avg_ms']}ms")

json.dump(rows, open(r"D:\Friendship_Castle\eval\alpha_ablation.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("→ alpha_ablation.json")
