import { readFileSync } from 'node:fs';
import { evaluate } from './search.mjs';

const data = JSON.parse(readFileSync(new URL('./index.json', import.meta.url)));
const metrics = evaluate(data);
console.table(metrics.map(({ mode, top1, top3, mrr }) => ({ mode, top1, top3, mrr: mrr.toFixed(3) })));
console.table(data.queries.map(({ query }, i) => ({
  query, ...Object.fromEntries(metrics.map(m => [m.mode, m.ranks[i] || 'miss']))
})));
