// Imported only when the visitor opts into running the model locally.
const hub = 'https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/751bff37182d3f1213fa05d7196b954e230abad9/';
const cdn = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.2/dist/';
let ready;

async function init(progress) {
  progress('Loading inference runtime…');
  const [ort, { Tokenizer }] = await Promise.all([
    import(cdn + 'ort.wasm.min.mjs'),
    import('https://cdn.jsdelivr.net/npm/@huggingface/tokenizers@0.3.0/dist/tokenizers.mjs')
  ]);
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = cdn;
  async function get(path) {
    const res = await fetch(hub + path, { credentials: 'omit' });
    if (!res.ok) throw new Error('Download failed for ' + path + ' (' + res.status + ')');
    return res;
  }
  const [config, vocabulary] = await Promise.all(['tokenizer_config.json', 'tokenizer.json']
    .map(async name => (await get(name)).json()));
  const tok = new Tokenizer(vocabulary, config);
  const size = 22972370;
  progress('Downloading model…');
  const stream = (await get('onnx/model_quantized.onnx')).body.getReader();
  const buf = new Uint8Array(size);
  let used = 0, shown = -1;
  for (;;) {
    const { value, done } = await stream.read();
    if (done) break;
    buf.set(value, used);
    used += value.length;
    const pct = Math.floor(used * 100 / size);
    if (pct !== shown) progress('Loading weights · ' + pct + '%');
    shown = pct;
  }
  if (used !== size) throw new Error('Incomplete weights');
  const digest = await crypto.subtle.digest('SHA-256', buf);
  const hex = Array.from(new Uint8Array(digest), x => x.toString(16).padStart(2, '0')).join('');
  if (hex !== 'afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1') throw new Error('Unexpected model checksum');
  progress('Preparing the model…');
  const session = await ort.InferenceSession.create(buf, { executionProviders: ['wasm'] });
  const ints = values => new ort.Tensor('int64', BigInt64Array.from(values, BigInt), [1, values.length]);
  return { session, tok, ints, Tensor: ort.Tensor };
}

export function initialize(progress) {
  if (!ready) ready = init(progress).catch(error => { ready = null; throw error; });
  return ready;
}
