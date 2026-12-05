# -*- coding: utf-8 -*-
"""合并某个课程目录下所有 md 为单一 content.txt
用法: python _merge_md.py <知识库名>
例:   python _merge_md.py cs_network
"""
import sys
import re
from pathlib import Path

def merge_knowledge(kb_name: str):
    base = Path(__file__).parent / "knowledge"
    kb_dir = base / kb_name
    raw_dir = kb_dir / "_raw"
    if not raw_dir.is_dir():
        print(f"[X] 缺 {kb_name}/_raw 目录，跳过")
        return

    out = []
    for md in sorted(raw_dir.rglob("*.md")):
        rel = md.relative_to(raw_dir)
        text = md.read_text(encoding="utf-8")

        # 删 Markdown 图片语法 ![alt](src)
        text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
        # 删锚点目录行（形如 "* [虚拟内存](#虚拟内存)"），它们是导航不是正文
        text = "\n".join(
            ln for ln in text.splitlines()
            if not (ln.strip().startswith(("* [", "- [")) and "](#" in ln)
        )
        # 行内锚点链接 [文字](#锚点) 替换为纯文字，消除正文导航噪声抢分
        text = re.sub(r"\[([^\]]*)\]\(#[^)]*\)", r"\1", text)
        # 删行内 HTML 标签（只匹配真正的标签，避免误吃正文里的 < 、> 数学符号）
        text = re.sub(r"</?[a-zA-Z][^>]*>", "", text)
        # 删代码围栏标记 ```  (保留代码内容)
        text = re.sub(r"```[a-zA-Z]*", "", text)
        # 连续空行压缩为 1 个
        text = re.sub(r"\n{3,}", "\n\n", text)

        out.append(f"=== {rel} ===")
        out.append(text.strip())
        out.append("")

    content = "\n\n".join(out)
    target = kb_dir / "content.txt"
    target.write_text(content, encoding="utf-8")
    print(f"[OK] {kb_name}: {len(content)} 字符 -> {target.name}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("用法: python _merge_md.py <知识库名>")
        sys.exit(1)
    merge_knowledge(sys.argv[1])