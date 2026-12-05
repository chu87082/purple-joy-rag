# -*- coding: utf-8 -*-
"""#15 溯源验证：对每个库用若干"原文表述题"，检索 top1，验证
index['files'] 精确定位到的文件是否合理（与 === 头/内容一致），并对比旧启发式。
"""
import os, sys, re
sys.path.insert(0, r"D:\Friendship_Castle")
os.environ["NO_PROXY"] = ""; os.environ["no_proxy"] = ""
from rag import load_index, retrieve

base = r"D:\Friendship_Castle\knowledge"

# 每库一个"原文表述/细节"问题
cases = {
    "cs_data_structure": "快速排序的哨兵划分的基准元素怎么选",
    "cs_os": "虚拟内存页置换的算法有哪些",
    "cs_network": "TCP 三次握手的过程",
    "cs_database": "事务的隔离级别有哪些",
    "lang_java": "Java 线程池的核心参数",
    "computer_organization": "指令流水线的数据冒险怎么解决",
    "compiler": "LR 分析中移进归约冲突",
    "discrete_math": "集合的幂集有多少子集",
    "cooking": "肉类焯水为什么要冷水下锅",
    "fashion": "小个子穿衣显高的技巧",
    "fitness": "有氧运动和无氧运动的区别",
    "pets": "狗狗为什么不能吃巧克力",
}

for lib, q in cases.items():
    pkl = os.path.join(base, lib, "content_index.pkl")
    if not os.path.exists(pkl):
        print(f"{lib}: 无索引"); continue
    idx = load_index(pkl)
    hits = retrieve(q, idx, k=1)
    if not hits:
        print(f"{lib}: 无命中"); continue
    chunk, score = hits[0]
    # 新方法：index['files'] 精确定位
    try:
        pos = idx["chunks"].index(chunk)
        f_new = idx["files"][pos]
    except Exception:
        f_new = "<回查失败>"
    # 旧方法：chunk 头 或 探针
    m = re.search(r"===\s*(.+?)\s*===\s*$", chunk, re.M)
    f_old_head = m.group(1).strip() if m else None
    print(f"{lib:22} top1={score:.3f} | files定位={f_new}")
    if f_old_head and f_old_head != f_new:
        print(f"    ⚠ 头部不一致: 旧头={f_old_head}")
