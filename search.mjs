// Terms preserve model names, including digits. Each query term scores once.
const stop = new Set('a an and are as at be by can do does for from how i in is it of on or the to what when which with'.split(' '));
const terms = text => (text.toLowerCase().match(/[a-z0-9]+/g) || []).filter(t => !stop.has(t));

export function cosine(a, b) {
  if (a.length !== b.length) throw new RangeError('Mismatched dimensions');
  let dot = 0, aa = 0, bb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    aa += a[i] * a[i];
    bb += b[i] * b[i];
  }
  return dot / (Math.sqrt(aa * bb) || 1);
}

export function index(papers) {
  const docs = papers.map(p => terms([p.label, p.title, p.note].join(' ')));
  const avg = docs.reduce((n, d) => n + d.length, 0) / docs.length;
  const df = new Map();
  for (const doc of docs) {
    for (const word of new Set(doc)) df.set(word, (df.get(word) || 0) + 1);
  }
  return function search(text, vector, mode = 'hybrid') {
    if (!vector && mode !== 'keyword') throw new Error('Vector required');
    const query = new Set(terms(text));
    const results = papers.map((paper, i) => {
      const doc = docs[i];
      let bm25 = 0;
      for (const term of query) {
        const tf = doc.reduce((n, t) => n + (term === t), 0);
        if (!tf) continue;
        const idf = Math.log(1 + (docs.length - df.get(term) + 0.5) / (df.get(term) + 0.5));
        bm25 += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * doc.length / avg));
      }
      return { paper, bm25, similarity: vector ? cosine(vector, paper.vector) : 0, fusion: 0 };
    });
    // Reciprocal rank fusion. A missing lexical match casts no vote.
    for (const key of ['similarity', 'bm25']) {
      const ranked = results.filter(r => key !== 'bm25' || r.bm25 > 0).sort((a, b) => b[key] - a[key]);
      ranked.forEach((r, i) => { r.fusion += 1 / (10 + i + 1); });
    }
    const key = { hybrid: 'fusion', keyword: 'bm25', vector: 'similarity' }[mode];
    if (!key) throw new RangeError('Unknown ranking mode');
    return results.filter(r => mode !== 'keyword' || r.bm25 > 0)
      .sort((a, b) => b[key] - a[key] || b.similarity - a.similarity);
  };
}

export function evaluate(data) {
  const search = index(data.papers);
  return ['keyword', 'vector', 'hybrid'].map(mode => {
    const ranks = data.queries.map(q => {
      const rows = search(q.query, mode === 'keyword' ? null : q.vector, mode);
      return rows.findIndex(r => r.paper.id === q.id) + 1;
    });
    return { mode, ranks, top1: ranks.filter(r => r === 1).length,
      top3: ranks.filter(r => r && r <= 3).length,
      mrr: ranks.reduce((s, r) => s + (r ? 1 / r : 0), 0) / ranks.length };
  });
}
