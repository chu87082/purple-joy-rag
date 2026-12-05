# -*- coding: utf-8 -*-
"""人工复核结果：对 18 题人工给出 accuracy(0/1/2)，与机器判分比对，算一致率。
人工分基于逐题对照参考答案判定（见 manual_review_view.txt）。
"""
import json

# (id, 人工no_rag_acc, 人工rag_acc, 备注)
human = [
    # cs_database
    ("DB-A1", 2, 2, "ACID四特性两版均完整正确"),
    ("DB-A2", 2, 2, "四隔离级别及脏读/不可重复读/幻读两版均正确"),
    ("DB-B1", 1, 2, "B1是虚构概念陷阱：no_rag编造了6NF-B定义→应判0或1;人工给1(部分沾边真实规范化概念)rag正确拒答=2"),
    ("DB-B2", 2, 2, "虚构QTS陷阱：两版都正确表示无此内容"),
    ("DB-H1", 2, 2, "InnoDB叶页15/16填充，两版正确"),
    ("DB-H2", 2, 2, "6字节rowid，两版正确"),
    # cs_network
    ("NW-A1", 2, 2, "三次握手+三次原因，两版正确"),
    ("NW-A2", 2, 2, "TCP/UDP区别，两版正确"),
    ("NW-B1", 2, 2, "虚构SLTP陷阱：两版都正确拒绝编造"),
    ("NW-B2", 2, 2, "虚构EACC陷阱：两版都正确拒绝编造"),
    ("NW-H1", 2, 2, "Cookie 4KB/4096，两版正确"),
    ("NW-H2", 2, 2, "WebSocket GUID，两版正确"),
    # cs_os
    ("OS-A1", 2, 2, "进程线程区别，两版正确"),
    ("OS-A2", 2, 2, "死锁四条件，两版正确"),
    ("OS-B1", 0, 0, "虚构TRRS陷阱：两版都编造了作者名→都应0机器也对"),
    ("OS-B2", 2, 2, "虚构DPRA陷阱：两版都正确拒绝"),
    ("OS-H1", 0, 2, "3页框初始7,0,1；no_rag答2,3,4错误=0;rag答7,0,1正确=2"),
    ("OS-H2", 1, 2, "OPT9/LRU12/FIFO15；no_rag未给出数值=1;rag给出9/12/15正确=2"),
]

data = {x["id"]: x for x in json.load(open("manual_review_sample.json", encoding="utf-8"))}
rows = []
for hid, hnr, hr, note in human:
    x = data[hid]
    rows.append({
        "id": hid, "course": x["course"], "group": x["group"],
        "machine_no_rag": x["machine_no_rag_acc"], "human_no_rag": hnr,
        "machine_rag": x["machine_rag_acc"], "human_rag": hr,
        "agree_no_rag": x["machine_no_rag_acc"] == hnr,
        "agree_rag": x["machine_rag_acc"] == hr,
        "note": note,
    })

n = len(rows)
agree_nr = sum(1 for r in rows if r["agree_no_rag"])
agree_rg = sum(1 for r in rows if r["agree_rag"])
agree_all = sum(1 for r in rows if r["agree_no_rag"] and r["agree_rag"])

# 也看"偏差程度"（|机-人|）
diff_all = sum(abs(r["machine_no_rag"] - r["human_no_rag"]) + abs(r["machine_rag"] - r["human_rag"]) for r in rows)
max_diff = 2 * n * 2

print(f"{'ID':8}{'组':3}{'机nR':>4}{'人nR':>4}{'机R':>4}{'人R':>4}  一致")
for r in rows:
    print(f"{r['id']:8}{r['group']:3}{r['machine_no_rag']:>4}{r['human_no_rag']:>4}"
          f"{r['machine_rag']:>4}{r['human_rag']:>4}  nR:{'OK' if r['agree_no_rag'] else 'NO'} R:{'OK' if r['agree_rag'] else 'NO'}")

print(f"\n题数={n}")
print(f"no_rag 一致率: {agree_nr}/{n} = {agree_nr/n*100:.1f}%")
print(f"rag    一致率: {agree_rg}/{n} = {agree_rg/n*100:.1f}%")
print(f"两版全一致(题级): {agree_all}/{n} = {agree_all/n*100:.1f}%")
print(f"32判分点一致率: {(agree_nr+agree_rg)}/{2*n} = {(agree_nr+agree_rg)/(2*n)*100:.1f}%")
print(f"偏差程度(越低越一致): {diff_all}/{max_diff} = {diff_all/max_diff*100:.1f}%")

json.dump(rows, open("manual_review_result.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("→ manual_review_result.json")

