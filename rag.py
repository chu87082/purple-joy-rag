"""RAG 检索模块：文档切段 + 向量化 + 相似度检索"""
import pickle
import re
from pathlib import Path
from typing import List, Tuple
import numpy as np
from fastembed import TextEmbedding

_MODEL_NAME = "BAAI/bge-small-zh-v1.5"
_model = None


def _get_model():
    global _model
    if _model is None:
        # 缓存固定在项目目录下，避免 %TEMP% 被清理后模型丢失、离线时触发联网下载
        _cache_dir = Path(__file__).parent / ".fastembed_cache"
        _model = TextEmbedding(_MODEL_NAME, cache_dir=str(_cache_dir))
    return _model


def _split_long_paragraph(p: str, max_len: int) -> List[str]:
    """超长段落：按中文句末标点切（不切英文句点，保护小数点和代码）"""
    sentences, cur = [], ""
    for ch in p:
        cur += ch
        if ch in "。！？!?":     # 去掉了英文句点 .
            sentences.append(cur)
            cur = ""
    if cur:
        sentences.append(cur)

    out, buf = [], ""
    for s in sentences:
        if len(s) > max_len:
            # 单句超长：优先在换行处切，避免切断表格行
            if buf:
                out.append(buf.strip())
                buf = ""
            while len(s) > max_len:
                cut = s.rfind("\n", 0, max_len)
                if cut < max_len // 2:
                    cut = max_len
                out.append(s[:cut].strip())
                s = s[cut:].strip()
            if s:
                buf = s
        elif len(buf) + len(s) < max_len:
            buf += s
        else:
            if buf:
                out.append(buf.strip())
            buf = s
    if buf:
        out.append(buf.strip())
    return out


_HEADING_RE = re.compile(r"^#{2,3}\s")


def _split_by_headings(text: str) -> List[Tuple[str, str]]:
    """按 ##/### 标题切分，返回 [(标题行, 标题下正文), ...]；无标题前缀时标题行为空串"""
    sections, cur_head, cur_lines = [], "", []
    for ln in text.split("\n"):
        if _HEADING_RE.match(ln):
            if cur_head or cur_lines:
                sections.append((cur_head, "\n".join(cur_lines)))
            cur_head, cur_lines = ln.strip(), []
        else:
            cur_lines.append(ln)
    if cur_head or cur_lines:
        sections.append((cur_head, "\n".join(cur_lines)))
    return sections


def _is_table(p: str) -> bool:
    """判断段落是否为 Markdown 表格块（任一行以 | 开头）"""
    return any(ln.strip().startswith("|") for ln in p.splitlines())


def split_text(text: str, min_len: int = 50, max_len: int = 500) -> List[str]:
    """按 ##/### 标题切块：标题并入其第一段正文/表格首部；表格段独立；超长段落二级切"""
    chunks = []
    pending_head = []  # 空 body 标题累积，拼到下一段有正文的块首部
    for head, body in _split_by_headings(text):
        paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
        if head:
            pending_head.append(head)
        if not paragraphs:
            continue
        # 累积的标题作块开头，拼到该 section 第一段（正文或表格）首部
        if pending_head:
            paragraphs[0] = "\n".join(pending_head) + "\n" + paragraphs[0]
            pending_head = []

        # 表格块独立成 chunk，并吸收紧邻的短引导句；其余段落走原合并逻辑
        rest = []
        for p in paragraphs:
            if _is_table(p):
                prefix = ""
                if rest and len(rest[-1]) < 20:
                    prefix = rest.pop()
                chunk = (prefix + "\n\n" + p) if prefix else p
                if len(chunk) >= min_len:
                    chunks.append(chunk)
            else:
                rest.append(p)

        buf = ""
        for p in rest:
            if len(p) < 20:
                continue
            if len(p) <= max_len:
                if len(buf) + len(p) + 2 < max_len:
                    buf = (buf + "\n\n" + p) if buf else p
                else:
                    if buf:
                        chunks.append(buf)
                    buf = p
            else:
                if buf:
                    chunks.append(buf)
                    buf = ""
                for seg in _split_long_paragraph(p, max_len):
                    if len(seg) >= min_len:
                        chunks.append(seg)
                    elif chunks:
                        chunks[-1] = chunks[-1] + "\n" + seg
        if buf:
            chunks.append(buf)

    filtered = [c for c in chunks if len(c) >= min_len]
    return filtered or chunks


_SRC_HEAD_RE = re.compile(r"^===\s*(.+?)\s*===\s*$", re.M)


def _split_text_with_sources(text: str):
    """按 content.txt 的 `=== 文件名 ===` 分段，逐段切块，返回 [(chunk, source_file), ...]。
    无 === 头时 source_file 为空串（交由上层兜底）。
    切块规则完全复用 split_text，保证 chunk 与旧索引一致，仅额外记录来源文件。"""
    # 用 === 头把全文切成 (source, body) 序列
    matches = list(_SRC_HEAD_RE.finditer(text))
    segments = []
    if not matches:
        segments.append(("", text))
    else:
        for i, m in enumerate(matches):
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            segments.append((m.group(1).strip(), text[start:end]))

    out = []
    for src, body in segments:
        for ch in split_text(body):
            out.append((ch, src))
    return out


def build_index(txt_path, index_path) -> int:
    """读文档 → 切段 → 算向量 → 存 pickle。返回 chunk 数。
    额外记录每个 chunk 的来源文件（index["files"]），供上层精确溯源；
    chunk 文本与切分规则不变，老代码读取不受影响（多一个键）。"""
    text = Path(txt_path).read_text(encoding="utf-8")
    pairs = _split_text_with_sources(text)
    chunks = [c for c, _ in pairs]
    files = [f for _, f in pairs]
    vectors = np.array(list(_get_model().embed(chunks)), dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.clip(norms, 1e-8, None)
    data = {"chunks": chunks, "vectors": vectors, "model": _MODEL_NAME, "files": files}
    Path(index_path).write_bytes(pickle.dumps(data))
    return len(chunks)


def load_index(index_path) -> dict:
    return pickle.loads(Path(index_path).read_bytes())


# ---- 检索增强：余弦候选召回 + BM25 融合重排 + MMR 去冗余 ----

_BM25_CACHE = {}       # key=id(index)，缓存 df/avgdl/doc tokens，避免每次检索重算
_BM25_K1 = 1.5
_BM25_B = 0.75
_CAND_N = 30           # 余弦候选池大小
_FUSED_ALPHA = 0.65    # 融合权重：0.65*余弦 + 0.35*bm25_norm
_MMR_LAMBDA = 0.7      # MMR 相关性权重（1-λ 为冗余惩罚）


def _char_bigrams(text: str) -> List[str]:
    """字符二元组：去空白、小写后按相邻字符滑窗切分"""
    s = re.sub(r"\s+", "", text).lower()
    if len(s) < 2:
        return []
    return [s[i:i + 2] for i in range(len(s) - 1)]


def _tokenize(text: str) -> dict:
    """返回 {二元组: 频次}"""
    tf = {}
    for bg in _char_bigrams(text):
        tf[bg] = tf.get(bg, 0) + 1
    return tf


def _bm25_stats(index: dict) -> dict:
    """构建并缓存某索引的 BM25 语料统计（df、avgdl、doc tokens）"""
    key = id(index)
    stats = _BM25_CACHE.get(key)
    if stats is not None:
        return stats
    tfs, dlens, df = [], [], {}
    for c in index["chunks"]:
        tf = _tokenize(c)
        tfs.append(tf)
        dlens.append(sum(tf.values()))
        for bg in tf:
            df[bg] = df.get(bg, 0) + 1
    n = len(index["chunks"])
    stats = {"tfs": tfs, "dlens": dlens, "df": df, "n": n,
             "avgdl": (sum(dlens) / n) if n else 0.0}
    _BM25_CACHE[key] = stats
    return stats


def _bm25_scores(query: str, index: dict, cand_idx: List[int]) -> List[float]:
    """候选池内各 chunk 的原始 BM25 分数"""
    stats = _bm25_stats(index)
    n, avgdl = stats["n"], stats["avgdl"]
    df, tfs, dlens = stats["df"], stats["tfs"], stats["dlens"]
    q_tf = _tokenize(query)
    idf = {t: np.log((n - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5) + 1.0) for t in q_tf}
    scores = []
    for i in cand_idx:
        tf, dl = tfs[i], dlens[i]
        s = 0.0
        for t in q_tf:
            f = tf.get(t, 0)
            if f == 0:
                continue
            norm = 1.0 - _BM25_B + _BM25_B * (dl / avgdl)
            s += idf[t] * (f * (_BM25_K1 + 1.0)) / (f + _BM25_K1 * norm)
        scores.append(s)
    return scores


def embed_query(query: str):
    """计算 query 的 L2 归一化向量（供调用方复用：多库路由时只算一次）。"""
    v = np.array(list(_get_model().embed([query]))[0], dtype=np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-8)


def retrieve(query: str, index: dict, k: int = 3, query_vec=None) -> List[Tuple[str, float]]:
    """输入问题，返回 [(chunk, 相似度), ...]。相似度仍为该 chunk 的原始余弦分
    （保证调用方 0.55 阈值语义不变）；内部先按余弦取候选池，再用 BM25 融合重排
    与 MMR 去冗余，提升相关性与多样性。
    query_vec：可选，已归一化的查询向量（由 embed_query() 预计算复用）；
    None 时内部现算，行为与旧版完全一致。"""
    chunks = index["chunks"]
    vectors = index["vectors"]
    n = len(chunks)
    if n == 0:
        return []
    if query_vec is None:
        q_vec = embed_query(query)
    else:
        q_vec = query_vec
    sims = vectors @ q_vec

    cand_n = min(_CAND_N, n)
    cand_idx = np.argsort(-sims)[:cand_n].tolist()
    cand_cos = [float(np.clip(sims[i], 0.0, 1.0)) for i in cand_idx]

    bm25 = _bm25_scores(query, index, cand_idx)
    max_bm = max(bm25) if bm25 else 0.0
    bm25_norm = [(b / max_bm) if max_bm > 0 else 0.0 for b in bm25]
    fused = [_FUSED_ALPHA * c + (1.0 - _FUSED_ALPHA) * b for c, b in zip(cand_cos, bm25_norm)]

    if k <= 0:
        return []
    # 首个结果固定为余弦最高项：保证返回列表的第一个相似度仍是"最大余弦分"，
    # 与旧逻辑一致，调用方 0.55 阈值判定语义不变；其余结果再按融合分 + MMR 去冗余。
    selected: List[int] = [0]  # cand_idx 按余弦降序，cand_idx[0] 即余弦最高项
    pool = list(range(1, len(cand_idx)))
    while pool and len(selected) < k:
        best_pos, best_score = -1, -1e18
        for pos in pool:
            red = 0.0
            for j in selected:
                d = float(np.dot(vectors[cand_idx[pos]], vectors[cand_idx[j]]))
                if d > red:
                    red = d
            score = _MMR_LAMBDA * fused[pos] - (1.0 - _MMR_LAMBDA) * red
            if score > best_score:
                best_score, best_pos = score, pos
        selected.append(best_pos)
        pool.remove(best_pos)

    return [(chunks[cand_idx[pos]], float(sims[cand_idx[pos]])) for pos in selected]