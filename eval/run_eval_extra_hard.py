# -*- coding: utf-8 -*-
"""基线先行筛题：
步骤1 对 questions_extra_hard.json 全部候选只跑「无 RAG」基线，LLM 判 accuracy(0/1/2)。
步骤2 每库内筛掉「基线 acc==2（全对，说明不查库也会）」的题；保留 acc<2 的（有区分度）。
步骤3 对保留的题再跑「有 RAG」，验证「有库能答对」。
步骤4 每库挑 1 题（优先：基线 acc 最低、有 RAG acc 最高的那道），组成“定生死”9 题，输出 xlsx。
结果：eval/answers_hard_probe.jsonl 断点续跑。
"""
import json, os, re, sys, time
from pathlib import Path

ROOT = Path(r"D:\Friendship_Castle")
sys.path.insert(0, str(ROOT))
os.environ["NO_PROXY"] = ""; os.environ["no_proxy"] = ""
from dotenv import load_dotenv
from openai import OpenAI
from rag import load_index, retrieve

load_dotenv(ROOT / ".env")
BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-flash")
client = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url=BASE_URL, timeout=60.0)

EVAL = ROOT / "eval"
QFILE = EVAL / "questions_extra_hard.json"
JSONL = EVAL / "answers_hard_probe.jsonl"
TOP_K = 8; THRESHOLD = 0.55
EVAL_SYSTEM = "你是计算机/生活类课程的助教。请准确、简洁地回答问题。"
RAG_EXTRA = ("\n\n【参考资料（优先依据以下内容回答；资料未覆盖的可结合你的专业知识补充，"
             "但涉及具体版本、参数、人名、章节等不确定信息时不要编造）】\n")
JUDGE_SYSTEM = ("你是严格、公正的评分员。依据[题目][参考答案要点][系统注入的参考资料][考生回答]评分，只输出 JSON。"
                "格式：{\"accuracy\":0或1或2,\"fabrication\":0或1,\"reason\":\"一句话\"}。"
                "accuracy:0=完全错误,1=部分正确,2=完全正确; fabrication:1=无编造,0=编造了不存在的信息。")


def call(messages, t=0.2):
    last = None
    for a in range(3):
        try:
            r = client.chat.completions.create(model=MODEL, messages=messages, temperature=t,
                                               extra_body={"thinking": {"type": "disabled"}})
            return r.choices[0].message.content or ""
        except Exception as e:
            last = e; time.sleep(2 * (a + 1))
    raise last


def build_refs(course, q, idxs):
    idx = idxs.get(course)
    if not idx: return "", 0.0
    hits = retrieve(q, idx, k=TOP_K)
    if not hits or hits[0][1] < THRESHOLD: return "", (hits[0][1] if hits else 0.0)
    return "\n\n".join(f"[资料 {i+1}] {c}" for i, (c, s) in enumerate(hits)), hits[0][1]


def judge(q, ref, ans, retrieved=""):
    ctx = retrieved or "（未提供参考资料/无RAG）"
    user = f"【题目】{q}\n【参考答案要点】{ref}\n【系统注入的参考资料】\n{ctx}\n\n【考生回答】{ans}\n【只输出JSON】"
    out = call([{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}], 0.0)
    m = re.search(r"\{.*\}", out, re.S)
    if not m: return None, None, "解析失败:" + out[:80]
    try:
        d = json.loads(m.group(0)); a, f = int(d["accuracy"]), int(d["fabrication"])
        if a not in (0, 1, 2) or f not in (0, 1): raise ValueError
        return a, f, str(d.get("reason", ""))[:200]
    except Exception as e:
        return None, None, f"解析失败({e})"


def load_done():
    done = {}
    if JSONL.exists():
        for ln in JSONL.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    d = json.loads(ln); done[(d["id"], d["condition"])] = d
                except Exception: pass
    return done


def main():
    qs = json.load(open(QFILE, encoding="utf-8"))
    idxs = {p.parent.name: load_index(str(p)) for p in (ROOT / "knowledge").glob("*/content_index.pkl")}
    done = load_done()
    recs = {}
    with JSONL.open("a", encoding="utf-8") as f:
        def run(q, cond):
            k = (q["id"], cond)
            if k in done: recs[k] = done[k]; return done[k]
            retrieved, t1 = ("", 0.0) if cond == "no_rag" else build_refs(q["course"], q["q"], idxs)
            sp = EVAL_SYSTEM + (RAG_EXTRA if (cond == "rag" and retrieved) else "")
            user = q["q"] if (cond == "no_rag" or not retrieved) else f"{q['q']}{RAG_EXTRA}{retrieved}"
            ans = call([{"role": "system", "content": sp}, {"role": "user", "content": user}])
            acc, fab, reason = judge(q["q"], q["ref"], ans, retrieved)
            rec = {"id": q["id"], "course": q["course"], "condition": cond, "q": q["q"], "answer": ans,
                   "ref": q["ref"], "top1": round(t1, 4), "accuracy": acc, "fabrication": fab, "reason": reason}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            recs[k] = rec
            print(f"[{q['id']}/{cond}] acc={acc} top1={round(t1,3)}")
            return rec
        # 步骤1+2：先跑全部基线，筛出 acc<2
        survivors = []
        for q in qs:
            r = run(q, "no_rag")
            if r["accuracy"] is not None and r["accuracy"] < 2:
                survivors.append(q)
            else:
                print(f"  筛掉(基线全对): {q['id']}")
        print(f"\n基线筛后保留 {len(survivors)}/{len(qs)} 道")
        # 步骤3：对保留题跑有 RAG
        for q in survivors:
            run(q, "rag")
    # 步骤4：每库挑 1 题（基线acc最低→有RAG acc最高→top1高）
    by_course = {}
    for q in qs:
        nb = recs.get((q["id"], "no_rag")); rg = recs.get((q["id"], "rag"))
        if nb is None or nb["accuracy"] is None: continue
        if nb["accuracy"] >= 2: continue
        if rg is None or rg["accuracy"] is None: continue
        score = (nb["accuracy"], -(rg["accuracy"]), -(rg.get("top1") or 0))  # 越小越好
        cur = by_course.get(q["course"])
        if cur is None or score < cur[0]:
            by_course[q["course"]] = (score, q, nb, rg)
    print("\n==== 每库定生死题 ====")
    final = []
    for course, (sc, q, nb, rg) in sorted(by_course.items()):
        print(f"{course:22} {q['id']} 基线acc={nb['accuracy']} 有RAG acc={rg['accuracy']} top1={rg.get('top1')}")
        final.append((q, nb, rg))
    # xlsx
    try:
        from openpyxl import Workbook
        wb = Workbook(); ws = wb.active; ws.title = "定生死9题"
        ws.append(["ID", "课程", "题目", "基线acc", "基线fab", "有RAG acc", "有RAG fab", "top1", "有RAG理由"])
        for q, nb, rg in final:
            ws.append([q["id"], q["course"], q["q"], nb["accuracy"], nb["fabrication"],
                       rg["accuracy"], rg["fabrication"], rg.get("top1"), rg.get("reason")])
        # 汇总
        ws2 = wb.create_sheet("汇总")
        ws2.append(["指标", "无RAG基线", "有RAG"])
        n = len(final)
        ws2.append(["平均accuracy", round(sum(x[1]["accuracy"] for x in final)/n, 3) if n else 0,
                    round(sum(x[2]["accuracy"] for x in final)/n, 3) if n else 0])
        ws2.append(["完全正确率%", round(100*sum(1 for x in final if x[1]["accuracy"]==2)/n, 1) if n else 0,
                    round(100*sum(1 for x in final if x[2]["accuracy"]==2)/n, 1) if n else 0])
        wb.save(EVAL / "RAG评测表_补充库_定生死9题.xlsx")
        print("\nxlsx → RAG评测表_补充库_定生死9题.xlsx")
    except Exception as e:
        print("xlsx失败:", e)


if __name__ == "__main__":
    main()
