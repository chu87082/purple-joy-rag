"""实测规模数字：代码行数 + 知识库块数/字符数/索引体积。
文档里的规模类数字一律以本脚本输出为准（python check_stats.py）。

行数口径（2026-11-27 定）：统一用 wc -l 的换行符计数。末行无换行符的文件，
编辑器/len(splitlines()) 会多显示 1 行（app.py 1159、rag.py 301、_merge_md.py 52），
属口径差而非代码变动，不得据此改文档数字。
"""
import glob
import os
import pickle
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(os.path.abspath(__file__))
CODE_FILES = ["app.py", "rag.py", "floating_pony.py", "llm_config.py", "_merge_md.py"]


def main():
    os.chdir(ROOT)
    print("== 代码行数（与 wc -l 同口径）==")
    counts = {}
    no_nl = []
    for f in CODE_FILES:
        with open(f, "rb") as fh:
            raw = fh.read()
        counts[f] = raw.count(b"\n")
        if not raw.endswith(b"\n"):
            no_nl.append(f"{f}({counts[f] + 1})")
        print(f"{f}: {counts[f]}")
    print(f"四模块合计: {sum(counts[f] for f in CODE_FILES[:4])}")
    if no_nl:
        print("注：末行无换行符，编辑器真实行数为 " + "、".join(no_nl) + "；文档统一用上面的 wc -l 口径")

    print("\n== 知识库（pickle 直读 content_index.pkl）==")
    rows = []
    for d in sorted(glob.glob("knowledge/*/")):
        name = os.path.basename(d.rstrip("/\\"))
        p = os.path.join(d, "content_index.pkl")
        if not os.path.exists(p):
            continue
        with open(p, "rb") as fh:
            n = len(pickle.load(fh)["chunks"])
        t = os.path.join(d, "content.txt")
        chars = len(open(t, encoding="utf-8").read()) if os.path.exists(t) else 0
        rows.append((name, n, chars, os.path.getsize(p) // 1024))
    for name, n, chars, size in sorted(rows, key=lambda r: -r[1]):
        print(f"{name}: {n} chunks / {chars} 字符 / {size} KB")
    print(f"目录库合计: {len(rows)} 库 / {sum(r[1] for r in rows)} chunks / {sum(r[3] for r in rows)} KB")
    p = "knowledge/deepseek_index.pkl"
    if os.path.exists(p):
        with open(p, "rb") as fh:
            n = len(pickle.load(fh)["chunks"])
        print(f"deepseek_api(单文件库): {n} chunks / {os.path.getsize(p) // 1024} KB")


if __name__ == "__main__":
    main()