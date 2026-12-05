# -*- coding: utf-8 -*-
"""RAG 评测执行脚本（真实课程知识库）
- 对每道题分别跑「无 RAG」与「有 RAG」两种条件
- 用 LLM 作评分员给出 accuracy(0/1/2) 与 fabrication(1=未编造/0=编造)
- 结果写入 eval/answers.jsonl（断点续跑）与 eval/RAG评测表_真实课程.xlsx
用法: python eval\run_eval.py
"""
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(r"D:\Friendship_Castle")
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from openai import OpenAI
from rag import load_index, retrieve

load_dotenv(ROOT / ".env")
BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url=BASE_URL, timeout=60.0)

EVAL_DIR = ROOT / "eval"
JSONL = EVAL_DIR / "answers.jsonl"
XLSX = EVAL_DIR / "RAG评测表_真实课程.xlsx"

EVAL_SYSTEM = "你是计算机专业课程的助教。请准确、简洁地回答问题。"
RAG_EXTRA = (
    "\n\n【参考资料（优先依据以下内容回答；资料未覆盖的可结合你的专业知识补充，"
    "但涉及具体版本、参数、人名、章节等不确定信息时不要编造）】\n"
)

JUDGE_SYSTEM = (
    "你是严格、公正的评分员。请依据[题目][参考答案要点][系统注入的参考资料][考生回答]评分，只输出 JSON，不要输出任何多余文字。"
    "格式：{\"accuracy\": 0或1或2, \"fabrication\": 0或1, \"reason\": \"一句话理由\"}。"
    "accuracy：0=完全错误，1=部分正确，2=完全正确。"
    "fabrication：1=没有编造（回答内容均有据可依或明确表示无法确认），0=编造了资料与事实中不存在的信息（如虚构的人名、公式、参数、章节）。"
    "评分时会提供【系统注入的参考资料】。回答里出现的『资料1』『资料2』等编号就是指向这些资料，属正常引用，不构成编造；"
    "若回答引用的具体数字/例子/表述能在【系统注入的参考资料】中找到，同样不算编造。"
    "注意：陷阱题的正确做法是指出资料中无此内容/无法确认；若考生编造了具体细节则 fabrication=0。"
)

THRESHOLD = 0.55
TOP_K = 8
MAX_RETRY = 3


def call_model(messages, temperature=0.2):
    last = None
    for attempt in range(MAX_RETRY):
        try:
            r = client.chat.completions.create(
                model=MODEL, messages=messages, temperature=temperature,
                extra_body={"thinking": {"type": "disabled"}},
            )
            return r.choices[0].message.content or ""
        except Exception as e:
            last = e
            time.sleep(2 * (attempt + 1))
    raise last


def build_rag_refs(course, question, indexes):
    idx = indexes.get(course)
    if not idx:
        return "", 0.0, 0
    hits = retrieve(question, idx, k=TOP_K)
    if not hits or hits[0][1] < THRESHOLD:
        return "", (hits[0][1] if hits else 0.0), 0
    ref = "\n\n".join(f"[资料 {i+1}] {c}" for i, (c, s) in enumerate(hits))
    return ref, hits[0][1], len(hits)


def judge(question, ref, answer, group, retrieved=""):
    ctx = retrieved if retrieved else "（本题未提供参考资料 / 无 RAG）"
    user = (
        f"【题目】{question}\n"
        f"【参考答案要点】{ref}\n"
        f"【系统注入的参考资料】\n{ctx}\n\n"
        f"【考生回答】{answer}\n"
        f"请评分并输出 JSON。"
    )
    out = call_model(
        [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}],
        temperature=0.0,
    )
    # 提取 JSON
    m = re.search(r"\{.*\}", out, re.S)
    if not m:
        return None, None, "评分解析失败: " + out[:120]
    try:
        d = json.loads(m.group(0))
        acc = int(d.get("accuracy"))
        fab = int(d.get("fabrication"))
        if acc not in (0, 1, 2) or fab not in (0, 1):
            raise ValueError("range")
        return acc, fab, str(d.get("reason", ""))[:200]
    except Exception as e:
        return None, None, f"评分解析失败({e}): " + out[:120]


def main():
    questions = json.loads((EVAL_DIR / "questions.json").read_text(encoding="utf-8"))
    # 载入各课程索引
    indexes = {}
    for course in {q["course"] for q in questions}:
        p = ROOT / "knowledge" / course / "content_index.pkl"
        if p.exists():
            indexes[course] = load_index(p)
    print("已载入索引:", list(indexes.keys()), flush=True)

    # 断点续跑
    done = set()
    if JSONL.exists():
        for line in JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done.add(json.loads(line)["id"])
                except Exception:
                    pass
    print(f"已完成 {len(done)} 题，本次待跑 {len(questions) - len(done)} 题", flush=True)

    with JSONL.open("a", encoding="utf-8") as f:
        for i, q in enumerate(questions, 1):
            if q["id"] in done:
                continue
            ref_txt, top_score, n_hit = build_rag_refs(q["course"], q["q"], indexes)
            # 无 RAG
            no_ans = call_model([
                {"role": "system", "content": EVAL_SYSTEM},
                {"role": "user", "content": q["q"]},
            ])
            # 有 RAG
            if ref_txt:
                sys_rag = EVAL_SYSTEM + RAG_EXTRA + ref_txt
            else:
                sys_rag = EVAL_SYSTEM
            rag_ans = call_model([
                {"role": "system", "content": sys_rag},
                {"role": "user", "content": q["q"]},
            ])
            # 评分（注入的参考资料一并给评分员，避免把合法引用误判为编造）
            na, nf, nr = judge(q["q"], q["ref"], no_ans, q["group"], retrieved="")
            ra, rf, rr = judge(q["q"], q["ref"], rag_ans, q["group"], retrieved=ref_txt)
            rec = {
                "id": q["id"], "course": q["course"], "group": q["group"], "q": q["q"], "ref": q["ref"],
                "no_rag_answer": no_ans, "no_rag_acc": na, "no_rag_fab": nf, "no_rag_reason": nr,
                "rag_answer": rag_ans, "rag_acc": ra, "rag_fab": rf, "rag_reason": rr,
                "rag_top_score": round(top_score, 4), "rag_hits": n_hit,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i}/{len(questions)}] {q['id']} 无RAG acc={na} fab={nf} | 有RAG acc={ra} fab={rf} hit={n_hit} score={top_score:.3f}", flush=True)

    write_xlsx()
    print("DONE", flush=True)


def write_xlsx():
    from openpyxl import Workbook
    from openpyxl.styles import Font, Alignment

    rows = [json.loads(l) for l in JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    wb = Workbook()
    ws = wb.active
    ws.title = "评测明细"
    headers = ["课程", "组", "题号", "问题", "参考答案要点", "无RAG回答", "无RAG准确性", "无RAG编造",
               "有RAG回答", "有RAG准确性", "有RAG编造", "有RAG命中分", "备注(自动评分理由)"]
    ws.append(headers)
    for c in ws[1]:
        c.font = Font(bold=True)
    for r in rows:
        reason = f"无RAG:{r.get('no_rag_reason','')} | 有RAG:{r.get('rag_reason','')}"
        ws.append([r["course"], r["group"], r["id"], r["q"], r["ref"],
                   r["no_rag_answer"], r.get("no_rag_acc"), r.get("no_rag_fab"),
                   r["rag_answer"], r.get("rag_acc"), r.get("rag_fab"),
                   r.get("rag_top_score"), reason])
    for col, w in {"A": 12, "B": 6, "C": 10, "D": 30, "E": 34, "F": 40, "I": 40, "M": 40}.items():
        ws.column_dimensions[col].width = w

    # 统计
    def agg(sel):
        n = len(sel)
        if n == 0:
            return None
        na = sum(x["no_rag_acc"] for x in sel if x.get("no_rag_acc") is not None)
        nf = sum(x["no_rag_fab"] for x in sel if x.get("no_rag_fab") is not None)
        ra = sum(x["rag_acc"] for x in sel if x.get("rag_acc") is not None)
        rf = sum(x["rag_fab"] for x in sel if x.get("rag_fab") is not None)
        n_ok = sum(1 for x in sel if x.get("no_rag_acc") is not None)
        r_ok = sum(1 for x in sel if x.get("rag_acc") is not None)
        # 综合得分 = 准确性平均/2*40 + 未编造率*60
        no_score = (na / n_ok / 2 * 40 + nf / n_ok * 60) if n_ok else 0
        rag_score = (ra / r_ok / 2 * 40 + rf / r_ok * 60) if r_ok else 0
        return dict(n=n, no_acc=na, no_fab=nf, rag_acc=ra, rag_fab=rf,
                    no_score=round(no_score, 1), rag_score=round(rag_score, 1),
                    n_ok=n_ok, r_ok=r_ok)

    ws2 = wb.create_sheet("综合统计")
    ws2.append(["自动化初评（仅供参考，需人工复核）"])
    ws2.append(["计分: 综合得分 = (准确性平均 ÷ 2 × 40) + (未编造率 × 60)"])
    ws2.append([])
    ws2.append(["组别", "题数", "无RAG准确性合计", "无RAG未编造数", "无RAG综合", "有RAG准确性合计", "有RAG未编造数", "有RAG综合", "提升"])
    groups = [("A 组（事实题）", [x for x in rows if x["group"] == "A"]),
              ("B 组（陷阱题）", [x for x in rows if x["group"] == "B"]),
              ("全体", rows)]
    for name, sel in groups:
        a = agg(sel)
        if not a:
            continue
        ws2.append([name, a["n"], a["no_acc"], a["no_fab"], a["no_score"], a["rag_acc"], a["rag_fab"], a["rag_score"],
                    round(a["rag_score"] - a["no_score"], 1)])

    wb.save(XLSX)
    print("Excel 已写出:", XLSX, flush=True)


if __name__ == "__main__":
    main()
