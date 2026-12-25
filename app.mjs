import { index, evaluate, cosine } from './search.mjs';

const $ = id => document.getElementById(id);
function make(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}
function svg(tag, attrs) {
  const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const key in attrs) node.setAttribute(key, attrs[key]);
  return node;
}
const colors = { Language: '#3f68dd', Retrieval: '#079680', Efficiency: '#dd7433',
  Vision: '#9a57cd', Generation: '#da516b', Alignment: '#bd9421' };
const tone = (node, topic) => node.style.setProperty('--tone', colors[topic]);
const status = text => $('status').textContent = text;
const data = await fetch('index.json').then(r => r.json()).catch(() => {
  status('The paper index could not load. Please refresh the page.');
  throw new Error('Missing paper index');
});
const { papers, edges, queries } = data;
const search = index(papers);
const vectors = new Map(queries.map(q => [q.query, q.vector]));
let selected, ranked, topic, worker, serial = 0;
const filters = new Map();

function graph() {
  const root = $('graph');
  root.replaceChildren();
  const coords = papers.map(p => [45 + p.point[0] * 610, 33 + p.point[1] * 360]);
  const focus = papers.indexOf(selected);
  const neighbors = new Set([focus]);
  for (const [a, b] of edges) {
    const line = svg('line', { x1: coords[a][0], y1: coords[a][1], x2: coords[b][0], y2: coords[b][1] });
    if (a === focus || b === focus) {
      neighbors.add(a); neighbors.add(b);
      line.classList.add('hot');
      tone(line, selected.topic);
    }
    root.append(line);
  }
  const boxes = coords.map(([x, y]) => [x - 10, y - 10, x + 10, y + 10]);
  const groups = [];
  const order = papers.map((_, i) => i).sort((a, b) => (b === focus) - (a === focus) ||
    neighbors.has(b) - neighbors.has(a));
  for (const i of order) {
    const p = papers[i], [x, y] = coords[i];
    const group = svg('g', {});
    tone(group, p.topic);
    const title = svg('title', {});
    title.textContent = p.title;
    const active = i === focus;
    if (active) group.classList.add('selected');
    if (topic && p.topic !== topic) group.classList.add('dim');
    const radius = active ? 12 : neighbors.has(i) ? 8 : 6;
    const target = svg('circle', { cx:x, cy:y, r:radius, tabindex: 0, role: 'button',
      'aria-label': 'Open ' + p.label, 'aria-pressed': active });
    group.append(title, svg('circle', { cx:x, cy:y, r:radius + 6, class:'halo' }), target);
    const w = p.label.length * (active ? 8.5 : 7) + 6;
    for (const [dx, dy] of [[0, -radius-11], [0, radius+11], [w/2+12, 0], [-w/2-12, 0]]) {
      const cx = Math.min(696-w/2, Math.max(w/2+4, x + dx)), cy = y + dy;
      const box = [cx-w/2, cy-8, cx+w/2, cy+8];
      if (cy < 9 || cy > 421 || boxes.some(([l,t,r,b]) =>
        box[2] > l && box[0] < r && box[3] > t && box[1] < b)) continue;
      const label = svg('text', { x:cx, y:cy+4, 'text-anchor':'middle' });
      label.textContent = p.label;
      // Bridge the whitespace between the caption and the circular hit area.
      const bridge = svg('line', { x1:x, y1:y, x2:cx, y2:cy });
      bridge.style.cssText = 'stroke:transparent;stroke-width:14px';
      group.append(bridge, label);
      boxes.push(box);
      break;
    }
    group.onclick = () => { browse(p); reveal(); };
    group.onkeydown = e => {
      if (e.key === 'Enter' || e.key === ' ') {
        e.preventDefault();
        group.onclick();
        root.querySelector('[aria-pressed=true]').focus({ preventScroll:true });
      }
    };
    groups.push(group);
  }
  root.append(...groups.reverse());
  if ($('plot').scrollWidth > $('plot').clientWidth) {
    $('plot').scrollLeft = coords[focus][0] - $('plot').clientWidth / 2;
  }
}

function reveal() {
  if (innerWidth <= 790) $('detail').scrollIntoView({ block: 'start' });
}
function render(heading) {
  filters.forEach((button, name) => {
    button.classList.toggle('active', name === topic);
    button.setAttribute('aria-pressed', name === topic);
  });
  graph();
  const detail = $('detail');
  const tag = make('span', selected.topic, 'tag');
  tag.prepend(make('i'));
  tone(tag, selected.topic);
  const header = make('div', undefined, 'row');
  header.append(tag, make('small', '20' + selected.id.slice(0, 2)));
  const link = make('a', 'Read on arXiv ↗');
  link.href = 'https://arxiv.org/abs/' + selected.id;
  link.target = '_blank';
  link.rel = 'noopener';
  detail.replaceChildren(header, make('h2', selected.title), make('p', selected.note), link);
  const items = make('div', undefined, 'items');
  $('list').replaceChildren(make('h3', heading), items);
  for (const { paper, score } of ranked) {
    const button = make('button', paper.label, 'item');
    button.prepend(make('i'));
    tone(button, paper.topic);
    button.classList.toggle('active', paper === selected);
    button.append(make('span', score));
    button.onclick = () => {
      const scroll = items.scrollTop;
      selected = paper;
      render(heading);
      $('list').lastChild.scrollTop = scroll;
      reveal();
    };
    items.append(button);
  }
}

function browse(p = papers[6], filter = null) {
  serial++;
  topic = filter;
  $('query').value = '';
  selected = p;
  ranked = papers.filter(item => filter ? item.topic === filter : item !== p)
    .map(paper => ({ paper, sim: cosine(p.vector, paper.vector) }))
    .sort((a,b) => b.sim - a.sim)
    .map(({paper, sim}) => ({paper, score:filter ? '20' + paper.id.slice(0, 2) : sim.toFixed(3)}));
  status('Select a node to explore related research. Custom vector and hybrid queries load about 36 MB once.');
  render(filter ? filter + ' · 6 papers' : 'Similar to ' + p.label + ' · cosine');
}

function show(text, vector, mode, reason = '') {
  topic = null;
  const rows = search(text, vector, mode);
  if (!rows.length) {
    browse();
    $('query').value = text;
    $('list').replaceChildren(make('h3', 'No keyword matches'));
    status(reason + 'No keyword matches. Try a broader term or one of the examples.');
    return;
  }
  const label = { keyword: 'BM25', hybrid: 'Fusion', vector: 'Cosine' }[mode];
  selected = rows[0].paper;
  ranked = rows.map(r => ({ paper: r.paper,
    score: mode === 'hybrid' ? r.fusion.toFixed(4) :
      mode === 'vector' ? r.similarity.toFixed(3) : r.bm25.toFixed(2) }));
  status(reason + label + ' ranking · ' + ranked.length + ' papers scored · ' +
    (mode === 'keyword' ? 'Local keyword search' : 'MiniLM · 384 dimensions'));
  render('Search results · ' + label);
}

function run(text) {
  const query = text.trim();
  const id = ++serial;
  if (!query) return browse();
  $('query').value = query;
  const mode = $('mode').value;
  if (mode === 'keyword') return show(query, null, mode);
  if (vectors.has(query)) return show(query, vectors.get(query), mode);
  status('Starting MiniLM in your browser…');
  const fallback = message => {
    if (serial !== id) return;
    worker?.terminate();
    worker = null;
    show(query, null, 'keyword', message + ' Using keywords. ');
  };
  try {
    worker ??= new Worker('./embed.mjs', { type:'module' });
    worker.onerror = () => fallback('Browser inference unavailable.');
    worker.onmessage = ({data}) => {
      if (serial !== id || (data.id && data.id !== id)) return;
      if (data.error) return fallback(data.error);
      if (data.text) return status(data.text);
      vectors.set(query, data.vector);
      show(query, data.vector, mode);
    };
    worker.postMessage({ id, query });
  } catch (err) { fallback(err.message); }
}

$('search').onsubmit = e => { e.preventDefault(); run($('query').value); };
$('mode').onchange = () => run($('query').value);
$('home').onclick = () => { $('mode').value = 'hybrid'; browse(); };
for (const [i, name] of ['Grounded answers', 'Fine-tuning', 'Image masks', 'Sentence similarity'].entries()) {
  const button = make('button', name);
  button.onclick = () => run(queries[i].query);
  $('examples').append(button);
}
for (const name of Object.keys(colors)) {
  const button = make('button', name);
  button.prepend(make('i'));
  tone(button, name);
  button.onclick = () => topic === name ? browse() : browse(papers.find(p => p.topic === name), name);
  filters.set(name, button);
  $('legend').append(button);
}

$('about').onclick = () => {
  $('body').innerHTML = '<h2>How search works</h2>' +
    '<p><b>Keyword</b> ranks matching terms with BM25. <b>Vector</b> compares your question with each paper’s title and short editorial summary using MiniLM. <b>Hybrid</b> combines the two rankings with reciprocal rank fusion.</p>' +
    '<p>Only compare scores within the same mode. A score is a ranking signal, not a probability that a paper is relevant.</p>' +
    '<p>The map uses a force layout of cosine neighbors. Lines indicate semantic proximity, not citations. Topic colors are hand assigned. On small screens, swipe across the graph to pan.</p>' +
    '<p>Examples use precomputed embeddings. A custom semantic search loads MiniLM from Hugging Face and the runtime from jsDelivr. Your question stays in your browser. If loading fails, the app reports the fallback to keyword search.</p>';
  $('modal').showModal();
};
$('bench').onclick = () => {
  const metrics = evaluate(data);
  const body = $('body');
  body.innerHTML = '<h2>Retrieval benchmark</h2><p>12 hand-written queries, each with one target paper. This small demonstration measures ranking on this collection only. MRR is the mean reciprocal rank of the target.</p>';
  const table = make('table');
  table.innerHTML = '<tr><th>Method</th><th>Top 1</th><th>Top 3</th><th>MRR</th></tr>';
  for (const m of metrics) {
    const row = table.insertRow();
    [m.mode, m.top1, m.top3, m.mrr.toFixed(3)].forEach(n => row.insertCell().textContent = n);
  }
  const ranks = make('table');
  ranks.innerHTML = '<tr><th>Question and target</th><th>BM25</th><th>Vector</th><th>Hybrid</th></tr>';
  queries.forEach((q, i) => {
    const row = ranks.insertRow();
    const button = make('button', q.query + ' · ' + papers.find(p => p.id === q.id).label);
    button.onclick = () => { $('modal').close(); run(q.query); };
    row.insertCell().append(button);
    metrics.forEach(m => row.insertCell().textContent = m.ranks[i] || '—');
  });
  body.append(table, make('p', 'Select a question to try it. Lower ranks are better.'), ranks);
  $('modal').showModal();
};
browse();
