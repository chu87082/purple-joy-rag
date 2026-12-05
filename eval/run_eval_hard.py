# -*- coding: utf-8 -*-
"""知识库专属难题评测：复用 run_eval 的函数，题库/输出独立。"""
import json
import sys
import time
from pathlib import Path

EVAL_DIR = Path(r"D:\Friendship_Castle\eval")
sys.path.insert(0, str(EVAL_DIR))
import run_eval as E

QFILE = EVAL_DIR / "questions_hard.json"
JSONL = EVAL_DIR / "answers_hard.jsonl"
XLSX = EVAL_DIR / "RAG评测表_难题集.xlsx"


def main():
    questions = json.loads(QFILE.read_text(encoding="utf-8"))
    indexes = {}
    for course in {q["course"] for q in questions}:
        p = Path(r"D:\Friendship_Castle") / "knowledge" / course / "content_index.pkl"
        if p.exists():
            indexes[course] = E.load_index(p)
    print("已载入索引:", list(indexes.keys()), flush=True)

    done = set()
    if JSONL.exists():
        for line in JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    done.add(json.loads(line)["id"])
                except Exception:
                    pass
    print(f"已完成 {len(done)}，待跑 {len(questions)-len(done)}", flush=True)

    with JSONL.open("a", encoding="utf-8") as f:
        for i, q in enumerate(questions, 1):
            if q["id"] in done:
                continue
            ref_txt, top_score, n_hit = E.build_rag_refs(q["course"], q["q"], indexes)
            no_ans = E.call_model([{"role": "system", "content": E.EVAL_SYSTEM},
                                   {"role": "user", "content": q["q"]}])
            sys_rag = (E.EVAL_SYSTEM + E.RAG_EXTRA + ref_txt) if ref_txt else E.EVAL_SYSTEM
            rag_ans = E.call_model([{"role": "system", "content": sys_rag},
                                    {"role": "user", "content": q["q"]}])
            na, nf, nr = E.judge(q["q"], q["ref"], no_ans, q["group"], retrieved="")
            ra, rf, rr = E.judge(q["q"], q["ref"], rag_ans, q["group"], retrieved=ref_txt)
            rec = {"id": q["id"], "course": q["course"], "group": q["group"], "q": q["q"], "ref": q["ref"],
                   "no_rag_answer": no_ans, "no_rag_acc": na, "no_rag_fab": nf, "no_rag_reason": nr,
                   "rag_answer": rag_ans, "rag_acc": ra, "rag_fab": rf, "rag_reason": rr,
                   "rag_top_score": round(top_score, 4), "rag_hits": n_hit}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            print(f"[{i}/{len(questions)}] {q['id']} 无RAG acc={na} fab={nf} | 有RAG acc={ra} fab={rf} hit={n_hit} score={top_score:.3f}", flush=True)

    write_xlsx()
    print("DONE", flush=True)


def write_xlsx():
    from openpyxl import Workbook
    from openpyxl.styles import Font
    rows = [json.loads(l) for l in JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    wb = Workbook(); ws = wb.active; ws.title = "难题明细"
    ws.append(["课程", "题号", "问题", "参考答案要点", "无RAG回答", "无RAG准确性", "无RAG编造",
               "有RAG回答", "有RAG准确性", "有RAG编造", "有RAG命中分", "备注(自动评分理由)"])
    for c in ws[1]: c.font = Font(bold=True)
    for r in rows:
        reason = f"无RAG:{r.get('no_rag_reason','')} | 有RAG:{r.get('rag_reason','')}"
        ws.append([r["course"], r["id"], r["q"], r["ref"], r["no_rag_answer"], r.get("no_rag_acc"),
                   r.get("no_rag_fab"), r["rag_answer"], r.get("rag_acc"), r.get("rag_fab"),
                   r.get("rag_top_score"), reason])
    for col, w in {"B": 8, "C": 40, "D": 40, "E": 45, "H": 45, "L": 45}.items():
        ws.column_dimensions[col].width = w

    n = len(rows)
    na = sum(x["no_rag_acc"] for x in rows); nf = sum(x["no_rag_fab"] for x in rows)
    ra = sum(x["rag_acc"] for x in rows); rf = sum(x["rag_fab"] for x in rows)
    no_score = na/n/2*40 + nf/n*60
    rag_score = ra/n/2*40 + rf/n*60
    ws2 = wb.create_sheet("难题统计")
    ws2.append(["知识库专属难题集（答案仅存在于课程资料中的具体事实）"])
    ws2.append(["计分: 综合得分 = (准确性平均 ÷ 2 × 40) + (未编造率 × 60)"])
    ws2.append([])
    ws2.append(["组别", "题数", "无RAG准确性合计", "无RAG未编造", "无RAG综合", "有RAG准确性合计", "有RAG未编造", "有RAG综合", "提升"])
    ws2.append(["难题集", n, na, nf, round(no_score, 1), ra, rf, round(rag_score, 1), round(rag_score-no_score, 1)])
    wb.save(XLSX)
    print("Excel:", XLSX, flush=True)
    print(f"汇总: 无RAG={no_score:.1f} 有RAG={rag_score:.1f} Δ={rag_score-no_score:.1f}", flush=True)


if __name__ == "__main__":
    main()
