# -*- coding: utf-8 -*-
"""补充库评测执行：对 questions_extra.json（9 库 × 3 题）跑「无 RAG / 有 RAG」对照 + LLM 判分。
复用 run_eval.py 的常量与判分口径（TOP_K=8, THRESHOLD=0.55, accuracy 0/1/2, fabrication 0/1）。
结果写 eval/answers_extra.jsonl（断点续跑）与 eval/RAG评测表_补充库.xlsx。
用法: python eval/run_eval_extra.py
"""
import json, os, re, sys, time
from pathlib import Path

ROOT = Path(r"D:\Friendship_Castle")
sys.path.insert(0, str(ROOT))
os.environ["NO_PROXY"] = ""
os.environ["no_proxy"] = ""

from dotenv import load_dotenv
from openai import OpenAI
from rag import load_index, retrieve

load_dotenv(ROOT / ".env")
BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url=BASE_URL, timeout=60.0)

EVAL_DIR = ROOT / "eval"
QFILE = EVAL_DIR / "questions_extra.json"
JSONL = EVAL_DIR / "answers_extra.jsonl"

TOP_K = 8
THRESHOLD = 0.55
MAX_RETRY = 3
EVAL_SYSTEM = "你是计算机/生活类课程的助教。请准确、简洁地回答问题。"
RAG_EXTRA = (
    "\n\n【参考资料（优先依据以下内容回答；资料未覆盖的可结合你的专业知识补充，"
    "但涉及具体版本、参数、人名、章节等不确定信息时不要编造）】\n"
)
JUDGE_SYSTEM = (
    "你是严格、公正的评分员。请依据[题目][参考答案要点][系统注入的参考资料][考生回答]评分，只输出 JSON，不要输出任何多余文字。"
    "格式：{\"accuracy\": 0或1或2, \"fabrication\": 0或1, \"reason\": \"一句话理由\"}。"
    "accuracy：0=完全错误，1=部分正确，2=完全正确。"
    "fabrication：1=没有编造（回答内容均有据可依或明确表示无法确认），0=编造了资料与事实中不存在的信息（如虚构的人名、公式、参数、章节）。"
)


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


def build_refs(course, question, indexes):
    idx = indexes.get(course)
    if not idx:
        return "", 0.0
    hits = retrieve(question, idx, k=TOP_K)
    if not hits or hits[0][1] < THRESHOLD:
        return "", (hits[0][1] if hits else 0.0)
    return "\n\n".join(f"[资料 {i+1}] {c}" for i, (c, s) in enumerate(hits)), hits[0][1]


def judge(question, ref, answer, retrieved=""):
    ctx = retrieved if retrieved else "（本次未提供参考资料 / 无 RAG）"
    user = (f"【题目】{question}\n【参考答案要点】{ref}\n【系统注入的参考资料】\n{ctx}\n\n"
            f"【考生回答】{answer}\n【只输出 JSON】")
    out = call_model([{"role": "system", "content": JUDGE_SYSTEM},
                      {"role": "user", "content": user}], temperature=0.0)
    m = re.search(r"\{.*\}", out, re.S)
    if not m:
        return None, None, "判分解析失败: " + out[:100]
    try:
        d = json.loads(m.group(0))
        acc, fab = int(d["accuracy"]), int(d["fabrication"])
        if acc not in (0, 1, 2) or fab not in (0, 1):
            raise ValueError("range")
        return acc, fab, str(d.get("reason", ""))[:200]
    except Exception as e:
        return None, None, f"判分解析失败({e}): " + out[:100]


def load_done():
    done = {}
    if JSONL.exists():
        for ln in JSONL.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                d = json.loads(ln)
                done[(d["id"], d["condition"])] = d
            except Exception:
                pass
    return done


def main():
    qs = json.load(open(QFILE, encoding="utf-8"))
    indexes = {}
    for pkl in (ROOT / "knowledge").glob("*/content_index.pkl"):
        indexes[pkl.parent.name] = load_index(str(pkl))
    done = load_done()
    rows = []
    with JSONL.open("a", encoding="utf-8") as f:
        for q in qs:
            course, qid = q["course"], q["id"]
            for cond in ("no_rag", "rag"):
                key = (qid, cond)
                if key in done:
                    rows.append(done[key]); continue
                retrieved, t1 = ("", 0.0) if cond == "no_rag" else build_refs(course, q["q"], indexes)
                sys_prompt = EVAL_SYSTEM
                if cond == "rag" and retrieved:
                    sys_prompt = EVAL_SYSTEM + RAG_EXTRA
                user = q["q"] if cond == "no_rag" or not retrieved else f"{q['q']}{RAG_EXTRA}{retrieved}"
                answer = call_model([{"role": "system", "content": sys_prompt},
                                     {"role": "user", "content": user}], temperature=0.2)
                acc, fab, reason = judge(q["q"], q["ref"], answer, retrieved)
                rec = {"id": qid, "course": course, "condition": cond, "q": q["q"],
                       "answer": answer, "ref": q["ref"], "retrieved": retrieved,
                       "top1": round(t1, 4), "accuracy": acc, "fabrication": fab, "reason": reason}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
                rows.append(rec)
                print(f"[{qid}/{cond}] acc={acc} fab={fab} top1={round(t1,3)}")
    # 汇总
    def agg(cond):
        rs = [r for r in rows if r["condition"] == cond and r["accuracy"] is not None]
        if not rs:
            return {}
        n = len(rs)
        return {"n": n, "acc_mean": round(sum(r["accuracy"] for r in rs) / n, 3),
                "acc_full%": round(100 * sum(1 for r in rs if r["accuracy"] == 2) / n, 1),
                "fab_ok%": round(100 * sum(1 for r in rs if r["fabrication"] == 1) / n, 1)}
    summ = {"no_rag": agg("no_rag"), "rag": agg("rag")}
    print("\n==== 汇总 ====")
    for k, v in summ.items():
        print(k, v)
    # 写 xlsx
    try:
        from openpyxl import Workbook
        wb = Workbook(); ws = wb.active; ws.title = "补充库评测"
        ws.append(["ID", "课程", "条件", "题目", "top1", "accuracy", "fabrication", "理由", "回答摘要"])
        for r in rows:
            ws.append([r["id"], r["course"], r["condition"], r["q"], r.get("top1"),
                       r.get("accuracy"), r.get("fabrication"), r.get("reason"),
                       (r.get("answer") or "")[:200]])
        ws2 = wb.create_sheet("汇总")
        ws2.append(["条件", "题数", "准确率均值", "完全正确%", "无编造%"])
        for k, v in summ.items():
            if v:
                ws2.append([k, v["n"], v["acc_mean"], v["acc_full%"], v["fab_ok%"]])
        outx = EVAL_DIR / "RAG评测表_补充库.xlsx"
        wb.save(outx)
        print("xlsx →", outx)
    except Exception as e:
        print("xlsx 写入失败:", e)


if __name__ == "__main__":
    main()
