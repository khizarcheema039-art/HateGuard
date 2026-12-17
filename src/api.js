let ROOT = (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');
export const setApiBase = (url) => { if (url?.trim()) ROOT = url.trim().replace(/\/$/, ''); };
async function request(path, options = {}) {
  const res = await fetch(`${ROOT}${path}`, options);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.detail || `Request failed (${res.status})`);
  return body;
}
export const api = {
  health: () => request('/api/health'),
  config: () => request('/api/config'),
  lexicon: () => request('/api/lexicon'),
  predict: (text) => request('/api/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text }) }),
  batch: (texts) => request('/api/predict-batch', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ texts }) }),
  csv: (file, column) => { const form = new FormData(); form.append('file', file); form.append('column', column); return request('/api/predict-csv', { method: 'POST', body: form }); },
  setThreshold: (threshold) => request('/api/config', { method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ threshold }) }),
};

// Deliberately labelled demo-only mock data; never used when real mode is selected.
export function mockPredict(text, threshold) {
  const tokens = text.toLowerCase().split(/\s+/).filter(Boolean);
  const indicative = ['bewakoof', 'ghatiya', 'harami', 'chutiya', 'lanat', 'randi', 'bhenchod'];
  const hits = indicative.filter((w) => tokens.some((t) => t.includes(w))).length;
  const score = Math.min(.97, .12 + hits * .17 + (text.length < 12 ? .15 : 0));
  const label = score > .5 ? 'HATEFUL' : 'NORMAL';
  const conf = Math.max(score, 1 - score);
  const p = label === 'HATEFUL' ? conf : 1 - conf;
  const review = Math.min(.96, 1 - conf + hits * .13 + (text.length < 12 ? .15 : .05));
  return { text, label, raw_probs: { HATEFUL: p, NORMAL: 1 - p }, calibrated_probs: { HATEFUL: p, NORMAL: 1 - p }, confidence: conf, p_hateful: p, char_p_hateful: null, disagreement: null, lexicon_hits: null, matched_words: [], memberships: { confidence: {}, disagreement: {}, lexicon: {}, parameters: 'DEMO' }, fired_rules: [], review_score: review, threshold, action: review >= threshold ? 'SEND TO HUMAN' : label === 'NORMAL' ? 'ALLOW' : 'FLAG', truncated: text.trim().split(/\s+/).length > 128, token_count: text.trim().split(/\s+/).filter(Boolean).length, timestamp: new Date().toISOString(), demo: true };
}

export function downloadFile(name, content, type = 'text/plain') {
  const url = URL.createObjectURL(new Blob([content], { type })); const a = document.createElement('a'); a.href = url; a.download = name; a.click(); URL.revokeObjectURL(url);
}
export function csvFor(rows) {
  const cols = ['text', 'label', 'confidence', 'p_hateful', 'char_p_hateful', 'disagreement', 'lexicon_hits', 'review_score', 'action', 'truncated', 'timestamp'];
  const q = (v) => `"${String(v ?? '').replaceAll('"', '""')}"`;
  return [cols.join(','), ...rows.map((r) => cols.map((c) => q(r[c])).join(','))].join('\n');
}
