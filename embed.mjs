import { initialize } from './runtime.mjs';

self.onmessage = async ({ data }) => {
  try {
    const { tok, session, ints } = await initialize(text => postMessage({ text }));
    const ids = tok.encode(data.query).ids;
    if (ids.length > 256) throw new Error('Please use a query of at most 256 tokens.');
    const result = await session.run({ input_ids: ints(ids), attention_mask: ints(ids.map(() => 1)),
      token_type_ids: ints(ids.map(() => 0)) });
    const hidden = result.last_hidden_state.data;
    const pooled = new Float64Array(384);
    for (let i = 0; i < hidden.length; i++) pooled[i % 384] += hidden[i] / ids.length;
    const norm = Math.hypot(...pooled) || 1;
    postMessage({ id: data.id, vector: pooled.map(v => v / norm) });
  } catch (e) {
    postMessage({ id: data.id, error: e.message });
  }
};
