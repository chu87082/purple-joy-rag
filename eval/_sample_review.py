# -*- coding: utf-8 -*-
"""分层抽样 18 题（3课程 × A/B/H 各2题），导出机器判分与参考答案，供人工复核。"""
import json, os
from collections import defaultdict

rows = []
for fn in ['answers.jsonl', 'answers_hard.jsonl']:
    if os.path.exists(fn):
        for ln in open(fn, encoding='utf-8'):
            if ln.strip():
                try: rows.append(json.loads(ln))
                except: pass

# 分层：course × group
buckets = defaultdict(list)
for r in rows:
    g = r.get('group') or ('H' if 'H' in r['id'] else 'A')
    buckets[(r['course'], g)].append(r)

sample = []
# 每桶取前 2 题（稳定抽样，便于复现）
target = 2
for key in sorted(buckets):
    sample.extend(buckets[key][:target])

# 导出便于人工复核的清单
out = []
for r in sample:
    out.append({
        'id': r['id'], 'course': r['course'], 'group': r.get('group') or ('H' if 'H' in r['id'] else 'A'),
        'q': r['q'], 'ref': r['ref'],
        'machine_no_rag_acc': r.get('no_rag_acc'), 'machine_rag_acc': r.get('rag_acc'),
        'no_rag_answer': (r.get('no_rag_answer') or '')[:300],
        'rag_answer': (r.get('rag_answer') or '')[:400],
    })
json.dump(out, open('manual_review_sample.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
print('抽样', len(out), '题 →', 'manual_review_sample.json')
for x in out:
    print(f"{x['id']:8} {x['course']:12} {x['group']} 机判: noRAG={x['machine_no_rag_acc']} RAG={x['machine_rag_acc']}")
