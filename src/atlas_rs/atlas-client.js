// Atlas RS client: similar items and recommendations on the device, from 1-bit RaBitQ codes.
// The browsing history passed to recommend() never leaves the page.
export class AtlasClient {
  constructor(items, codes, factors) {
    this.dim = items.dim;
    this.count = items.count;
    this.columns = items.columns;
    this.currency = items.currency;
    this.codes = codes;
    this.factors = factors;
    this.bytes = items.dim / 8;
    if (codes.length !== this.count * this.bytes || factors.length !== this.count)
      throw new Error("the bundle files do not match each other");
    this.row = new Map(items.columns.id.map((id, i) => [String(id), i]));
  }

  static async load(base) {
    const get = async (name) => {
      const r = await fetch(`${base.replace(/\/$/, "")}/${name}`);
      if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
      return r;
    };
    const [items, codes, factors] = await Promise.all([
      get("items.json").then((r) => r.json()),
      get("codes.bin").then((r) => r.arrayBuffer()),
      get("factors.bin").then((r) => r.arrayBuffer()),
    ]);
    return new AtlasClient(items, new Uint8Array(codes), new Float32Array(factors));
  }

  // Estimated cosine of every item to a unit vector given in the rotated space (see POST /embed).
  scores(q) {
    if (q.length !== this.dim) throw new Error(`expected ${this.dim} values, got ${q.length}`);
    const { bytes, count, codes, factors } = this;
    const table = new Float32Array(bytes * 256);
    for (let b = 0; b < bytes; b++)
      for (let v = 0; v < 256; v++) {
        let s = 0;
        for (let i = 0; i < 8; i++) s += (v >> i) & 1 ? q[8 * b + i] : -q[8 * b + i];
        table[b * 256 + v] = s;
      }
    const out = new Float32Array(count);
    const scale = 1 / Math.sqrt(this.dim);
    for (let n = 0, p = 0; n < count; n++) {
      let s = 0;
      for (let b = 0; b < bytes; b++, p++) s += table[b * 256 + codes[p]];
      out[n] = (s * scale) / factors[n];
    }
    return out;
  }

  item(i, score) {
    const out = { score };
    for (const [name, values] of Object.entries(this.columns)) out[name] = values[i];
    return out;
  }

  top(scores, k, skip = new Set(), accept = () => true) {
    const order = Array.from(scores.keys()).filter((i) => !skip.has(i));
    order.sort((a, b) => scores[b] - scores[a]);
    const out = [];
    for (const i of order) {
      if (out.length >= k) break;
      const item = this.item(i, scores[i]);
      if (accept(item)) out.push(item);
    }
    return out;
  }

  // Search with a query vector obtained from the server.
  search(q, k = 10, accept) {
    return this.top(this.scores(q), k, undefined, accept);
  }

  similar(id, k = 10, accept) {
    return this.recommend([id], k, accept);
  }

  // `history` lists product ids, oldest first. Recent ones weigh more.
  recommend(history, k = 10, accept, halfLife = 5) {
    const rows = history.map((id) => this.row.get(String(id)));
    if (!rows.length || rows.includes(undefined)) throw new Error("unknown product id in the history");
    const q = new Float32Array(this.dim);
    rows.forEach((r, n) => {
      const w = 0.5 ** ((rows.length - 1 - n) / halfLife);
      for (let i = 0; i < this.dim; i++)
        q[i] += (this.codes[r * this.bytes + (i >> 3)] >> (i & 7)) & 1 ? w : -w;
    });
    const norm = Math.hypot(...q) || 1;
    return this.top(this.scores(q.map((x) => x / norm)), k, new Set(rows), accept);
  }
}
