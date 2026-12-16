// Shared Markdown and localization helpers for the docs harness.

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export function mdCode(value) {
  return `\`${String(value).replaceAll('`', '\\`')}\``;
}

export function mdCodeList(values) {
  return values.map(mdCode).join(', ');
}

export function loadLocale(locale) {
  const file = path.resolve(
    path.dirname(fileURLToPath(import.meta.url)),
    '..',
    'locales',
    `${locale}.json`,
  );
  return JSON.parse(fs.readFileSync(file, 'utf8'));
}

function flattenKeys(obj, prefix = '') {
  const out = [];
  for (const [key, value] of Object.entries(obj)) {
    const next = prefix ? `${prefix}.${key}` : key;
    if (value && typeof value === 'object' && !Array.isArray(value)) {
      out.push(...flattenKeys(value, next));
    } else {
      out.push(next);
    }
  }
  return out;
}

function placeholdersIn(text) {
  if (typeof text !== 'string') return [];
  return [...text.matchAll(/\{([a-zA-Z0-9_]+)\}/g)].map((m) => m[1]).sort();
}

// Locale keys may contain dots inside a literal segment (form ids such as
// "eigh.standard", evidence ids such as "source.api-traits"). Resolve the
// longest matching literal prefix before descending into nested objects.
function resolveLocaleKey(obj, key) {
  if (obj === null || obj === undefined) return undefined;
  if (typeof obj !== 'object') return undefined;
  const parts = key.split('.');
  for (let count = parts.length; count >= 1; count -= 1) {
    const literal = parts.slice(0, count).join('.');
    if (Object.prototype.hasOwnProperty.call(obj, literal)) {
      if (count === parts.length) return obj[literal];
      return resolveLocaleKey(obj[literal], parts.slice(count).join('.'));
    }
  }
  return undefined;
}

export function createT(localeData) {
  const lookup = (key) => resolveLocaleKey(localeData, key);
  const t = (key, vars = {}) => {
    const template = lookup(key);
    if (typeof template !== 'string') {
      throw new Error(`locale key ${key} is missing (locale ${localeData.locale})`);
    }
    return template.replace(/\{([a-zA-Z0-9_]+)\}/g, (_m, name) => {
      if (!(name in vars)) {
        throw new Error(`missing placeholder {${name}} for ${key} (locale ${localeData.locale})`);
      }
      return String(vars[name]);
    });
  };
  t.has = (key) => typeof lookup(key) === 'string';
  t.raw = (key) => lookup(key);
  return t;
}

// Keys and placeholder sets must match between locales; translated prose may
// differ, but the facts interpolated into it are supplied by the same renderer.
export function checkLocaleParity(en, zh) {
  const issues = [];
  const enKeys = flattenKeys(en).sort();
  const zhKeys = flattenKeys(zh).sort();
  const enSet = new Set(enKeys);
  const zhSet = new Set(zhKeys);
  for (const key of enKeys) if (!zhSet.has(key)) issues.push(`zh-hans missing key ${key}`);
  for (const key of zhKeys) if (!enSet.has(key)) issues.push(`en missing key ${key}`);
  for (const key of enKeys) {
    if (!zhSet.has(key)) continue;
    const enVal = resolveLocaleKey(en, key);
    const zhVal = resolveLocaleKey(zh, key);
    if (typeof enVal !== 'string' || typeof zhVal !== 'string') continue;
    const enPh = placeholdersIn(enVal).join(',');
    const zhPh = placeholdersIn(zhVal).join(',');
    if (enPh !== zhPh) {
      issues.push(`placeholder mismatch for ${key}: en [${enPh}] vs zh-hans [${zhPh}]`);
    }
  }
  return issues;
}

export function mdTable(headers, rows) {
  const escCell = (cell) => String(cell).replaceAll('|', '\\|').replaceAll('\n', ' ');
  const lines = [];
  lines.push(`| ${headers.map(escCell).join(' | ')} |`);
  lines.push(`| ${headers.map(() => '---').join(' | ')} |`);
  for (const row of rows) lines.push(`| ${row.map(escCell).join(' | ')} |`);
  return lines.join('\n');
}

export function mdList(items) {
  return items.map((item) => `- ${item}`).join('\n');
}

export function uniqueInOrder(values) {
  const seen = new Set();
  const out = [];
  for (const value of values) {
    if (!seen.has(value)) {
      seen.add(value);
      out.push(value);
    }
  }
  return out;
}

export function sortByOrder(values, order) {
  const index = new Map(order.map((v, i) => [v, i]));
  return [...values].sort((a, b) => (index.get(a) ?? 999) - (index.get(b) ?? 999));
}

export function sha256Hex(text) {
  // Small SHA-256 implementation kept dependency-free for the harness.
  const K = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
  ];
  const bytes = new TextEncoder().encode(text);
  const bitLen = bytes.length * 8;
  const paddedLen = Math.ceil((bytes.length + 9) / 64) * 64;
  const buf = new Uint8Array(paddedLen);
  buf.set(bytes);
  buf[bytes.length] = 0x80;
  const view = new DataView(buf.buffer);
  view.setUint32(paddedLen - 8, Math.floor(bitLen / 0x100000000));
  view.setUint32(paddedLen - 4, bitLen >>> 0);
  const H = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
  const rotr = (x, n) => (x >>> n) | (x << (32 - n));
  const w = new Uint32Array(64);
  for (let offset = 0; offset < paddedLen; offset += 64) {
    for (let i = 0; i < 16; i += 1) w[i] = view.getUint32(offset + i * 4);
    for (let i = 16; i < 64; i += 1) {
      const s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >>> 3);
      const s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }
    let [a, b, c, d, e, f, g, h] = H;
    for (let i = 0; i < 64; i += 1) {
      const S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const ch = (e & f) ^ (~e & g);
      const temp1 = (h + S1 + ch + K[i] + w[i]) >>> 0;
      const S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;
      h = g;
      g = f;
      f = e;
      e = (d + temp1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (temp1 + temp2) >>> 0;
    }
    H[0] = (H[0] + a) >>> 0;
    H[1] = (H[1] + b) >>> 0;
    H[2] = (H[2] + c) >>> 0;
    H[3] = (H[3] + d) >>> 0;
    H[4] = (H[4] + e) >>> 0;
    H[5] = (H[5] + f) >>> 0;
    H[6] = (H[6] + g) >>> 0;
    H[7] = (H[7] + h) >>> 0;
  }
  return H.map((x) => x.toString(16).padStart(8, '0')).join('');
}
