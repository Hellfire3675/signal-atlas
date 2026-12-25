"""Build a small semantic search index and a deterministic force-directed map."""
import csv
import json
import numpy as np
from weights import model, ROOT


def read(name):
    with (ROOT / name).open(encoding='utf8') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def embed(session, tokenizer, text):
    ids = np.array([tokenizer.encode(text).ids[:256]], dtype=np.int64)
    features = session.run(None, dict(input_ids=ids, attention_mask=np.ones_like(ids),
                                      token_type_ids=np.zeros_like(ids)))[0][0]
    pooled = features.mean(axis=0)
    return pooled / np.linalg.norm(pooled)


def layout(x):
    """Project nearest-neighbor links, independent of the manually assigned topics."""
    sim = x @ x.T
    np.fill_diagonal(sim, -1)
    edges = set()
    for i, row in enumerate(sim):
        for j in np.argsort(-row)[:3]:
            edges.add(tuple(sorted([i, int(j)])))
    links = np.zeros_like(sim)
    for i, j in sorted(edges):
        links[i, j] = links[j, i] = max(0.05, sim[i, j]) ** 2
    p = np.random.default_rng(3675).normal(size=(len(x), 2))
    for step in range(600):
        delta = p[:, None, :] - p[None, :, :]
        dist2 = np.square(delta).sum(-1) + 0.001
        force = ((0.21 / dist2 - links)[:, :, None] * delta).sum(1) - 0.05 * p
        p += np.clip(force, -1, 1) * (0.14 * (1 - step / 600) + 0.003)
    p = (p - p.min(0)) / np.ptp(p, axis=0)
    return p.round(5).tolist(), sorted(edges)


def build():
    session, tok = model()
    papers, queries = read('papers.tsv'), read('queries.tsv')
    docs = np.array([embed(session, tok, p['title'] + '. ' + p['note']) for p in papers])
    points, edges = layout(docs)
    for p, point, vec in zip(papers, points, docs):
        p.update(point=point, vector=np.round(vec.astype(float), 6).tolist())
    for q in queries:
        q['vector'] = np.round(embed(session, tok, q['query']).astype(float), 6).tolist()
    data = dict(papers=papers, edges=edges, queries=queries)
    (ROOT / "index.json").write_text(json.dumps(data, separators=(',', ':')), encoding="utf8")
    print(f"{len(papers)} documents, {len(edges)} edges and {len(queries)} benchmark queries")


if __name__ == '__main__':
    build()
