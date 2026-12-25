import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { index, evaluate, cosine } from './search.mjs';

const data = JSON.parse(readFileSync(new URL('./index.json', import.meta.url)));
const { papers, queries, edges } = data;
const search = index(papers);

test('paper IDs and normalized 384-dimensional embeddings', () => {
  assert.equal(new Set(papers.map(p => p.id)).size,36);
  for (const item of [...papers,...queries]) {
    assert.equal(item.vector.length,384);
    assert.ok(Math.abs(Math.hypot(...item.vector)-1)<0.00001);
  }
});
test('cosine handles zero, orthogonal and opposite vectors', () => {
  assert.equal(cosine([0],[1]),0);
  assert.equal(cosine([0,1],[1,0]),0);
  assert.equal(cosine([1],[-1]),-1);
  assert.throws(() => cosine([1],[1,2]),RangeError);
});
test('every three-neighbor edge appears in the undirected map', () => {
  const links = new Set(edges.map(([a,b]) => a + ':' + b));
  assert.equal(links.size,edges.length);
  for (const [i, p] of papers.entries()) {
    assert.ok(p.point.every(v => v >= 0 && v <= 1));
    const nearest = papers.map((q,j) => [j,cosine(p.vector,q.vector)]).filter(([j]) => i !== j)
      .sort((a,b) => b[1]-a[1]).slice(0,3);
    for (const [j] of nearest) assert.ok(links.has(Math.min(i,j) + ':' + Math.max(i,j)));
  }
});
test('keyword retrieval handles case, stop words and empty matches', () => {
  assert.equal(search('qlora', null,'keyword')[0].paper.label, 'QLoRA');
  assert.deepEqual(search('is the',null,'keyword'), []);
  assert.deepEqual(search('unindexedword',null,'keyword'), []);
});
test('no lexical hits means hybrid ranks exactly like cosine', () => {
  const vector = queries[2].vector;
  const ids = mode => search('zzzz',vector,mode).map(r => r.paper.id);
  assert.deepEqual(ids('hybrid'), ids('vector'));
  assert.throws(() => search('RAG',null,'vector'));
});
test('an exact match in both lists gets two rank-one votes', () => {
  const row = search('QLoRA',papers.find(p => p.label === 'QLoRA').vector)[0];
  assert.equal(row.fusion,2/11);
});
test('benchmark targets exist and the published metrics reproduce', () => {
  assert.ok(queries.every(q => papers.some(p => p.id === q.id)));
  assert.deepEqual(evaluate(data).map(r => [r.mode,r.top1,r.top3,r.mrr.toFixed(3)]),
    [['keyword',10,12,'0.903'],['vector',9,12,'0.861'],['hybrid',10,12,'0.917']]);
});
