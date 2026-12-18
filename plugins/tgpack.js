// Standalone Raganork plugin: upload this file alone to a GitHub Gist.
// Converts Telegram sticker & custom emoji packs (.webp, .png, .webm, .mp4, .tgs)
// into WhatsApp sticker packs using a built-in JS-native TGS/Lottie renderer.

const { Module } = require("../main");
const config = require("../config");
const { getTempSubdir, loadBaileys } = require("../core/helpers");
const { helpPrefix } = require("../core/plugins/registry");
const WebP = require("node-webpmux");
const fs = require("fs").promises;
const fsc = require("fs");
const path = require("path");
const zlib = require("zlib");
const crypto = require("crypto");
const { spawn } = require("child_process");

// =================================================================
//                          CONSTANTS
// =================================================================

const MAX_PACK_SIZE = 60;
const MIN_PACK_SIZE = 3;
const EXIF_PACK_DEFAULT = "TG-Sticker-Pack";
const MAX_STATIC_BYTES = 150 * 1024;
const MAX_ANIMATED_TARGET_BYTES = 490 * 1024;
const MAX_ANIMATED_HARD_BYTES = 1024 * 1024;
const BATCH_SIZE = 4;
const FETCH_TIMEOUT_MS = 30000;
const FFMPEG_BIN = process.env.FFMPEG_PATH || "ffmpeg";
const DEFAULT_TGS_SIZE = 512;
const DEFAULT_TGS_FPS = 18;
const KAPPA = 0.5522847498307936;
const DEG2RAD = Math.PI / 180;

// =================================================================
//                   PURE-JS ZIP (STORE / LEVEL 0)
// =================================================================

const CRC32_TABLE = (() => {
  if (typeof zlib.crc32 === "function") return null;
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    table[i] = c >>> 0;
  }
  return table;
})();

function crc32(buf) {
  if (typeof zlib.crc32 === "function") return zlib.crc32(buf) >>> 0;
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = CRC32_TABLE[(c ^ buf[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

/**
 * Builds an uncompressed (STORE, method 0) ZIP archive buffer in memory.
 * @param {Array<{ name: string, data: Buffer | Uint8Array }>} entries
 * @returns {Buffer}
 */
function createStoreZip(entries) {
  const localParts = [];
  const centralParts = [];
  let offset = 0;

  for (const entry of entries) {
    const nameBuf = Buffer.from(entry.name, "utf8");
    const dataBuf = Buffer.isBuffer(entry.data) ? entry.data : Buffer.from(entry.data);
    const crc = crc32(dataBuf);
    const size = dataBuf.length;

    const local = Buffer.alloc(30 + nameBuf.length);
    local.writeUInt32LE(0x04034b50, 0); // local file header signature
    local.writeUInt16LE(20, 4);         // version needed to extract
    local.writeUInt16LE(0x0800, 6);     // UTF-8 filename flag
    local.writeUInt16LE(0, 8);          // compression method: STORE
    local.writeUInt16LE(0, 10);         // mod time
    local.writeUInt16LE(0, 12);         // mod date
    local.writeUInt32LE(crc, 14);
    local.writeUInt32LE(size, 18);      // compressed size
    local.writeUInt32LE(size, 22);      // uncompressed size
    local.writeUInt16LE(nameBuf.length, 26);
    local.writeUInt16LE(0, 28);         // extra length
    nameBuf.copy(local, 30);

    localParts.push(local, dataBuf);

    const central = Buffer.alloc(46 + nameBuf.length);
    central.writeUInt32LE(0x02014b50, 0); // central dir header signature
    central.writeUInt16LE(20, 4);         // version made by
    central.writeUInt16LE(20, 6);         // version needed
    central.writeUInt16LE(0x0800, 8);     // UTF-8 filename flag
    central.writeUInt16LE(0, 10);         // compression: STORE
    central.writeUInt16LE(0, 12);         // mod time
    central.writeUInt16LE(0, 14);         // mod date
    central.writeUInt32LE(crc, 16);
    central.writeUInt32LE(size, 20);
    central.writeUInt32LE(size, 24);
    central.writeUInt16LE(nameBuf.length, 28);
    central.writeUInt16LE(0, 30);         // extra length
    central.writeUInt16LE(0, 32);         // comment length
    central.writeUInt16LE(0, 34);         // disk start
    central.writeUInt16LE(0, 36);         // internal attrs
    central.writeUInt32LE(0, 38);         // external attrs
    central.writeUInt32LE(offset, 42);    // local header offset
    nameBuf.copy(central, 46);

    centralParts.push(central);
    offset += local.length + size;
  }

  const centralDirSize = centralParts.reduce((s, b) => s + b.length, 0);
  const eocd = Buffer.alloc(22);
  eocd.writeUInt32LE(0x06054b50, 0);      // EOCD signature
  eocd.writeUInt16LE(0, 4);               // disk number
  eocd.writeUInt16LE(0, 6);               // central dir disk
  eocd.writeUInt16LE(entries.length, 8);
  eocd.writeUInt16LE(entries.length, 10);
  eocd.writeUInt32LE(centralDirSize, 12);
  eocd.writeUInt32LE(offset, 16);
  eocd.writeUInt16LE(0, 20);

  return Buffer.concat([...localParts, ...centralParts, eocd]);
}

// =================================================================
//                  JS-NATIVE TGS / LOTTIE RENDERER
// =================================================================

// --- 2D Affine Matrix helpers: [a, b, c, d, tx, ty] ---
// x' = a*x + c*y + tx, y' = b*x + d*y + ty

function matIdentity() {
  return [1, 0, 0, 1, 0, 0];
}

function matMul(m1, m2) {
  return [
    m1[0] * m2[0] + m1[2] * m2[1],
    m1[1] * m2[0] + m1[3] * m2[1],
    m1[0] * m2[2] + m1[2] * m2[3],
    m1[1] * m2[2] + m1[3] * m2[3],
    m1[0] * m2[4] + m1[2] * m2[5] + m1[4],
    m1[1] * m2[4] + m1[3] * m2[5] + m1[5],
  ];
}

function matInvert(m) {
  const det = m[0] * m[3] - m[1] * m[2];
  if (Math.abs(det) < 1e-12) return matIdentity();
  const inv = 1 / det;
  return [
    m[3] * inv,
    -m[1] * inv,
    -m[2] * inv,
    m[0] * inv,
    (m[2] * m[5] - m[3] * m[4]) * inv,
    (m[1] * m[4] - m[0] * m[5]) * inv,
  ];
}

function matTranslate(tx, ty) {
  return [1, 0, 0, 1, tx, ty];
}

function matRotate(rad) {
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  return [c, s, -s, c, 0, 0];
}

function matScale(sx, sy) {
  return [sx, 0, 0, sy, 0, 0];
}

function matSkewAxis(skewDeg, axisDeg) {
  if (!skewDeg) return matIdentity();
  const sk = -skewDeg * DEG2RAD;
  const ax = axisDeg * DEG2RAD;
  const tanSk = Math.tan(Math.max(-1.55, Math.min(1.55, sk)));
  return matMul(matRotate(-ax), matMul([1, 0, tanSk, 1, 0, 0], matRotate(ax)));
}

function matApply(m, x, y) {
  return [m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]];
}

// --- Cubic Bezier easing solver ---

function sampleBezier(a, b, t) {
  return ((1 - 3 * b + 3 * a) * t + (3 * b - 6 * a)) * t * t + 3 * a * t;
}

function sampleBezierSlope(a, b, t) {
  return (3 * (1 - 3 * b + 3 * a) * t + 2 * (3 * b - 6 * a)) * t + 3 * a;
}

function solveCubicBezier(x1, y1, x2, y2, x) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  if (x1 === y1 && x2 === y2) return x;

  let t = x;
  for (let i = 0; i < 6; i++) {
    const slope = sampleBezierSlope(x1, x2, t);
    if (Math.abs(slope) < 1e-6) break;
    const err = sampleBezier(x1, x2, t) - x;
    if (Math.abs(err) < 1e-6) return sampleBezier(y1, y2, t);
    t -= err / slope;
    if (t < 0 || t > 1) break;
  }

  let lo = 0;
  let hi = 1;
  t = x;
  for (let i = 0; i < 16; i++) {
    const cur = sampleBezier(x1, x2, t);
    if (Math.abs(cur - x) < 1e-6) break;
    if (cur < x) lo = t;
    else hi = t;
    t = 0.5 * (lo + hi);
  }
  return sampleBezier(y1, y2, t);
}

// --- Lottie property evaluation ---

function isKeyframeArray(k) {
  return Array.isArray(k) && k.length > 0 && typeof k[0] === "object" && k[0] !== null && "t" in k[0];
}

function numVal(v, fallback = 0) {
  if (typeof v === "number") return Number.isFinite(v) ? v : fallback;
  if (Array.isArray(v) && typeof v[0] === "number") return v[0];
  return fallback;
}

function arrVal(v, fallback) {
  if (Array.isArray(v)) return v;
  if (typeof v === "number") return [v];
  return fallback;
}

function easeComponent(kf, rawT, idx) {
  if (!kf.o || !kf.i) return rawT;
  const ox = Array.isArray(kf.o.x) ? kf.o.x[Math.min(idx, kf.o.x.length - 1)] : kf.o.x;
  const oy = Array.isArray(kf.o.y) ? kf.o.y[Math.min(idx, kf.o.y.length - 1)] : kf.o.y;
  const ix = Array.isArray(kf.i.x) ? kf.i.x[Math.min(idx, kf.i.x.length - 1)] : kf.i.x;
  const iy = Array.isArray(kf.i.y) ? kf.i.y[Math.min(idx, kf.i.y.length - 1)] : kf.i.y;
  if (ox == null || oy == null || ix == null || iy == null) return rawT;
  return solveCubicBezier(ox, oy, ix, iy, rawT);
}

function evalSpatialBezier(s, e, to, ti, t) {
  const p0x = s[0] || 0;
  const p0y = s[1] || 0;
  const p3x = e[0] || 0;
  const p3y = e[1] || 0;
  const p1x = p0x + (to[0] || 0);
  const p1y = p0y + (to[1] || 0);
  const p2x = p3x + (ti[0] || 0);
  const p2y = p3y + (ti[1] || 0);

  // Arc-length reparameterization with 16 segments for constant speed along curved paths
  const N = 16;
  const lens = new Float64Array(N + 1);
  let px = p0x;
  let py = p0y;
  for (let k = 1; k <= N; k++) {
    const u = k / N;
    const iu = 1 - u;
    const cx = iu * iu * iu * p0x + 3 * iu * iu * u * p1x + 3 * iu * u * u * p2x + u * u * u * p3x;
    const cy = iu * iu * iu * p0y + 3 * iu * iu * u * p1y + 3 * iu * u * u * p2y + u * u * u * p3y;
    lens[k] = lens[k - 1] + Math.hypot(cx - px, cy - py);
    px = cx;
    py = cy;
  }
  const total = lens[N];
  let u = t;
  if (total > 1e-6) {
    const target = t * total;
    let seg = 1;
    while (seg < N && lens[seg] < target) seg++;
    const segLen = lens[seg] - lens[seg - 1];
    const frac = segLen > 1e-6 ? (target - lens[seg - 1]) / segLen : 0;
    u = (seg - 1 + frac) / N;
  }
  const iu = 1 - u;
  return [
    iu * iu * iu * p0x + 3 * iu * iu * u * p1x + 3 * iu * u * u * p2x + u * u * u * p3x,
    iu * iu * iu * p0y + 3 * iu * iu * u * p1y + 3 * iu * u * u * p2y + u * u * u * p3y,
  ];
}

function evalProp(prop, frame, fallback, isSpatial = false) {
  if (prop == null) return fallback;
  if (typeof prop === "number" || Array.isArray(prop)) return prop;
  if (prop.s && prop.x != null && prop.y != null) {
    return [numVal(evalProp(prop.x, frame, 0)), numVal(evalProp(prop.y, frame, 0))];
  }
  const k = prop.k;
  if (k == null) return fallback;
  if (!prop.a && !isKeyframeArray(k)) return k;
  if (!isKeyframeArray(k)) return k;

  const last = k.length - 1;
  if (frame <= k[0].t) return k[0].s !== undefined ? k[0].s : fallback;
  if (frame >= k[last].t) {
    if (k[last].s !== undefined) return k[last].s;
    if (last > 0 && k[last - 1].e !== undefined) return k[last - 1].e;
    if (last > 0 && k[last - 1].s !== undefined) return k[last - 1].s;
    return fallback;
  }

  let idx = 0;
  for (let i = 0; i < last; i++) {
    if (frame >= k[i].t && frame <= k[i + 1].t) {
      idx = i;
      break;
    }
  }
  const kf = k[idx];
  const next = k[idx + 1];
  const startVal = kf.s;
  const endVal = next.s !== undefined ? next.s : kf.e;
  if (startVal === undefined) return fallback;
  if (kf.h === 1 || endVal === undefined || next.t <= kf.t) return startVal;

  const rawT = (frame - kf.t) / (next.t - kf.t);

  if (typeof startVal === "number") {
    const t = easeComponent(kf, rawT, 0);
    return startVal + (numVal(endVal, startVal) - startVal) * t;
  }

  if (Array.isArray(startVal)) {
    const endArr = arrVal(endVal, startVal);
    if (
      isSpatial &&
      startVal.length >= 2 &&
      Array.isArray(kf.to) &&
      Array.isArray(kf.ti) &&
      (kf.to[0] || kf.to[1] || kf.ti[0] || kf.ti[1])
    ) {
      const t = easeComponent(kf, rawT, 0);
      return evalSpatialBezier(startVal, endArr, kf.to, kf.ti, t);
    }
    const len = Math.min(startVal.length, endArr.length);
    const out = new Array(len);
    for (let c = 0; c < len; c++) {
      const t = easeComponent(kf, rawT, c);
      out[c] = startVal[c] + (endArr[c] - startVal[c]) * t;
    }
    return out;
  }

  return startVal;
}

function evalScalar(prop, frame, fallback = 0) {
  return numVal(evalProp(prop, frame, fallback), fallback);
}

function evalVec2(prop, frame, fallback = [0, 0], isSpatial = false) {
  const v = evalProp(prop, frame, fallback, isSpatial);
  if (Array.isArray(v)) return [v[0] || 0, v[1] || 0];
  return fallback;
}

function evalColor(prop, frame) {
  const v = evalProp(prop, frame, [0, 0, 0]);
  if (!Array.isArray(v)) return [0, 0, 0, 1];
  const scale = v[0] > 1.001 || v[1] > 1.001 || v[2] > 1.001 ? 1 / 255 : 1;
  return [
    Math.max(0, Math.min(255, Math.round((v[0] || 0) * scale * 255))),
    Math.max(0, Math.min(255, Math.round((v[1] || 0) * scale * 255))),
    Math.max(0, Math.min(255, Math.round((v[2] || 0) * scale * 255))),
    v.length >= 4 ? Math.max(0, Math.min(1, v[3] * scale)) : 1,
  ];
}

function unwrapShapeData(val) {
  if (!val) return null;
  if (Array.isArray(val)) return val[0] || null;
  return val;
}

function evalShape(prop, frame) {
  if (!prop || prop.k == null) return null;
  const k = prop.k;
  if (!prop.a && !isKeyframeArray(k)) return unwrapShapeData(k);
  if (!isKeyframeArray(k)) return unwrapShapeData(k);

  const last = k.length - 1;
  if (frame <= k[0].t) return unwrapShapeData(k[0].s);
  if (frame >= k[last].t) {
    return unwrapShapeData(k[last].s !== undefined ? k[last].s : k[last - 1]?.e ?? k[last - 1]?.s);
  }

  let idx = 0;
  for (let i = 0; i < last; i++) {
    if (frame >= k[i].t && frame <= k[i + 1].t) {
      idx = i;
      break;
    }
  }
  const kf = k[idx];
  const next = k[idx + 1];
  const s = unwrapShapeData(kf.s);
  const e = unwrapShapeData(next.s !== undefined ? next.s : kf.e);
  if (!s) return null;
  if (kf.h === 1 || !e || next.t <= kf.t) return s;

  const t = easeComponent(kf, (frame - kf.t) / (next.t - kf.t), 0);
  const n = Math.min(s.v?.length || 0, e.v?.length || 0);
  if (n === 0) return s;

  const v = new Array(n);
  const inp = new Array(n);
  const out = new Array(n);
  for (let i = 0; i < n; i++) {
    v[i] = [s.v[i][0] + (e.v[i][0] - s.v[i][0]) * t, s.v[i][1] + (e.v[i][1] - s.v[i][1]) * t];
    const si = s.i?.[i] || [0, 0];
    const ei = e.i?.[i] || [0, 0];
    inp[i] = [si[0] + (ei[0] - si[0]) * t, si[1] + (ei[1] - si[1]) * t];
    const so = s.o?.[i] || [0, 0];
    const eo = e.o?.[i] || [0, 0];
    out[i] = [so[0] + (eo[0] - so[0]) * t, so[1] + (eo[1] - so[1]) * t];
  }
  return { c: Boolean(s.c), v, i: inp, o: out };
}

function evalTransformMatrix(ks, frame, autoOrient = false) {
  if (!ks) return { matrix: matIdentity(), opacity: 1 };
  const a = evalVec2(ks.a, frame, [0, 0]);
  const p = evalVec2(ks.p, frame, [0, 0], true);
  const s = evalVec2(ks.s, frame, [100, 100]);
  let r = evalScalar(ks.r ?? ks.rz, frame, 0);
  const sk = evalScalar(ks.sk, frame, 0);
  const sa = evalScalar(ks.sa, frame, 0);
  const o = Math.max(0, Math.min(1, evalScalar(ks.o, frame, 100) / 100));

  if (autoOrient && ks.p) {
    const pPrev = evalVec2(ks.p, frame - 0.05, p, true);
    const pNext = evalVec2(ks.p, frame + 0.05, p, true);
    const dx = pNext[0] - pPrev[0];
    const dy = pNext[1] - pPrev[1];
    if (dx * dx + dy * dy > 1e-8) {
      r += Math.atan2(dy, dx) / DEG2RAD;
    }
  }

  let m = matTranslate(p[0], p[1]);
  if (r) m = matMul(m, matRotate(r * DEG2RAD));
  if (sk) m = matMul(m, matSkewAxis(sk, sa));
  if (s[0] !== 100 || s[1] !== 100) m = matMul(m, matScale(s[0] / 100, s[1] / 100));
  if (a[0] || a[1]) m = matMul(m, matTranslate(-a[0], -a[1]));

  return { matrix: m, opacity: o };
}

// --- Bezier Path & Shape Geometry Builders ---
// A subpath is { closed: boolean, pts: Array<[x, y]> } (flattened polyline)
// or before flattening: { closed: boolean, v: [], i: [], o: [] }

function flattenCubic(pts, x0, y0, x1, y1, x2, y2, x3, y3, tolSq, depth = 0) {
  const dx = x3 - x0;
  const dy = y3 - y0;
  const d1 = Math.abs((x1 - x3) * dy - (y1 - y3) * dx);
  const d2 = Math.abs((x2 - x3) * dy - (y2 - y3) * dx);
  if (depth >= 9 || (d1 + d2) * (d1 + d2) <= tolSq * (dx * dx + dy * dy + 1e-6)) {
    pts.push([x3, y3]);
    return;
  }
  const x01 = (x0 + x1) * 0.5, y01 = (y0 + y1) * 0.5;
  const x12 = (x1 + x2) * 0.5, y12 = (y1 + y2) * 0.5;
  const x23 = (x2 + x3) * 0.5, y23 = (y2 + y3) * 0.5;
  const x012 = (x01 + x12) * 0.5, y012 = (y01 + y12) * 0.5;
  const x123 = (x12 + x23) * 0.5, y123 = (y12 + y23) * 0.5;
  const x0123 = (x012 + x123) * 0.5, y0123 = (y012 + y123) * 0.5;
  flattenCubic(pts, x0, y0, x01, y01, x012, y012, x0123, y0123, tolSq, depth + 1);
  flattenCubic(pts, x0123, y0123, x123, y123, x23, y23, x3, y3, tolSq, depth + 1);
}

function bezierShapeToPolyline(shape, tolSq = 0.2) {
  if (!shape || !shape.v || shape.v.length < 2) return null;
  const { v, i: inp, o: out, c: closed } = shape;
  const n = v.length;
  const segCount = closed ? n : n - 1;
  const pts = [[v[0][0], v[0][1]]];
  for (let s = 0; s < segCount; s++) {
    const a = v[s];
    const b = v[(s + 1) % n];
    const ao = out?.[s] || [0, 0];
    const bi = inp?.[(s + 1) % n] || [0, 0];
    if (ao[0] === 0 && ao[1] === 0 && bi[0] === 0 && bi[1] === 0) {
      pts.push([b[0], b[1]]);
    } else {
      flattenCubic(
        pts,
        a[0], a[1],
        a[0] + ao[0], a[1] + ao[1],
        b[0] + bi[0], b[1] + bi[1],
        b[0], b[1],
        tolSq,
      );
    }
  }
  return { closed: Boolean(closed), pts };
}

function buildRectShape(item, frame) {
  const [cx, cy] = evalVec2(item.p, frame, [0, 0]);
  const [w, h] = evalVec2(item.s, frame, [0, 0]);
  const hw = w * 0.5;
  const hh = h * 0.5;
  const r = Math.max(0, Math.min(evalScalar(item.r, frame, 0), Math.abs(hw), Math.abs(hh)));
  const ccw = item.d === 3;

  if (r <= 1e-4) {
    const v = ccw
      ? [[cx + hw, cy - hh], [cx - hw, cy - hh], [cx - hw, cy + hh], [cx + hw, cy + hh]]
      : [[cx + hw, cy - hh], [cx + hw, cy + hh], [cx - hw, cy + hh], [cx - hw, cy - hh]];
    const z = [0, 0];
    return { c: true, v, i: [z, z, z, z], o: [z, z, z, z] };
  }

  const k = r * KAPPA;
  const v = [
    [cx + hw, cy - hh + r],
    [cx + hw, cy + hh - r],
    [cx + hw - r, cy + hh],
    [cx - hw + r, cy + hh],
    [cx - hw, cy + hh - r],
    [cx - hw, cy - hh + r],
    [cx - hw + r, cy - hh],
    [cx + hw - r, cy - hh],
  ];
  const o = [[0, 0], [0, k], [0, 0], [-k, 0], [0, 0], [0, -k], [0, 0], [k, 0]];
  const inp = [[0, -k], [0, 0], [k, 0], [0, 0], [0, k], [0, 0], [-k, 0], [0, 0]];
  if (ccw) {
    v.reverse();
    const newO = inp.slice().reverse();
    const newI = o.slice().reverse();
    return { c: true, v, i: newI, o: newO };
  }
  return { c: true, v, i: inp, o };
}

function buildEllipseShape(item, frame) {
  const [cx, cy] = evalVec2(item.p, frame, [0, 0]);
  const [w, h] = evalVec2(item.s, frame, [0, 0]);
  const rx = w * 0.5;
  const ry = h * 0.5;
  const kx = rx * KAPPA;
  const ky = ry * KAPPA;
  const ccw = item.d === 3;
  const v = [
    [cx, cy - ry],
    [cx + rx, cy],
    [cx, cy + ry],
    [cx - rx, cy],
  ];
  const o = [[kx, 0], [0, ky], [-kx, 0], [0, -ky]];
  const inp = [[-kx, 0], [0, -ky], [kx, 0], [0, ky]];
  if (ccw) {
    v.reverse();
    return { c: true, v, i: o.slice().reverse(), o: inp.slice().reverse() };
  }
  return { c: true, v, i: inp, o };
}

function buildPolystarShape(item, frame) {
  const isStar = item.sy !== 2;
  const numPts = Math.max(3, Math.round(evalScalar(item.pt, frame, 5)));
  const [cx, cy] = evalVec2(item.p, frame, [0, 0]);
  const rot = (evalScalar(item.r, frame, 0) - 90) * DEG2RAD;
  const outerR = evalScalar(item.or, frame, 50);
  const innerR = isStar ? evalScalar(item.ir, frame, outerR * 0.5) : outerR;
  const outerRound = evalScalar(item.os, frame, 0) / 100;
  const innerRound = isStar ? evalScalar(item.is, frame, 0) / 100 : 0;
  const dir = item.d === 3 ? -1 : 1;

  const totalVerts = isStar ? numPts * 2 : numPts;
  const step = (Math.PI * 2) / totalVerts;
  const v = [];
  const inp = [];
  const out = [];

  for (let k = 0; k < totalVerts; k++) {
    const isOuter = !isStar || k % 2 === 0;
    const rad = isOuter ? outerR : innerR;
    const round = isOuter ? outerRound : innerRound;
    const ang = rot + dir * k * step;
    const px = cx + Math.cos(ang) * rad;
    const py = cy + Math.sin(ang) * rad;
    v.push([px, py]);
    if (round) {
      const tLen = (Math.PI * 2 * rad * round) / (totalVerts * 4);
      const tx = -Math.sin(ang) * dir * tLen;
      const ty = Math.cos(ang) * dir * tLen;
      inp.push([-tx, -ty]);
      out.push([tx, ty]);
    } else {
      inp.push([0, 0]);
      out.push([0, 0]);
    }
  }
  return { c: true, v, i: inp, o: out };
}

function applyRoundCornersToShape(shape, radius) {
  if (!shape || !shape.v || shape.v.length < 2 || radius <= 1e-4) return shape;
  const { v, i: inp, o: out, c: closed } = shape;
  const n = v.length;
  const nv = [];
  const ni = [];
  const no = [];

  for (let k = 0; k < n; k++) {
    const cur = v[k];
    const ci = inp?.[k] || [0, 0];
    const co = out?.[k] || [0, 0];
    const isSharp =
      Math.abs(ci[0]) < 1e-4 && Math.abs(ci[1]) < 1e-4 &&
      Math.abs(co[0]) < 1e-4 && Math.abs(co[1]) < 1e-4;

    if (!isSharp || (!closed && (k === 0 || k === n - 1))) {
      nv.push(cur);
      ni.push(ci);
      no.push(co);
      continue;
    }

    const prev = v[(k - 1 + n) % n];
    const next = v[(k + 1) % n];
    const v1x = prev[0] - cur[0], v1y = prev[1] - cur[1];
    const v2x = next[0] - cur[0], v2y = next[1] - cur[1];
    const l1 = Math.hypot(v1x, v1y);
    const l2 = Math.hypot(v2x, v2y);
    if (l1 < 1e-4 || l2 < 1e-4) {
      nv.push(cur);
      ni.push(ci);
      no.push(co);
      continue;
    }

    const d1 = Math.min(radius, l1 * 0.5);
    const d2 = Math.min(radius, l2 * 0.5);
    const p1 = [cur[0] + (v1x / l1) * d1, cur[1] + (v1y / l1) * d1];
    const p2 = [cur[0] + (v2x / l2) * d2, cur[1] + (v2y / l2) * d2];
    const c1 = [(cur[0] - p1[0]) * KAPPA, (cur[1] - p1[1]) * KAPPA];
    const c2 = [(cur[0] - p2[0]) * KAPPA, (cur[1] - p2[1]) * KAPPA];

    nv.push(p1, p2);
    ni.push([0, 0], c2);
    no.push(c1, [0, 0]);
  }
  return { c: closed, v: nv, i: ni, o: no };
}

function polylineLength(pts) {
  let total = 0;
  for (let i = 1; i < pts.length; i++) {
    total += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
  }
  return total;
}

function slicePolyline(pts, d0, d1) {
  if (d1 <= d0 + 1e-5 || pts.length < 2) return null;
  const out = [];
  let acc = 0;
  for (let i = 1; i < pts.length; i++) {
    const ax = pts[i - 1][0], ay = pts[i - 1][1];
    const bx = pts[i][0], by = pts[i][1];
    const segLen = Math.hypot(bx - ax, by - ay);
    if (segLen < 1e-7) continue;
    const nextAcc = acc + segLen;
    if (nextAcc >= d0 && acc <= d1) {
      const t0 = Math.max(0, (d0 - acc) / segLen);
      const t1 = Math.min(1, (d1 - acc) / segLen);
      const sx = ax + (bx - ax) * t0;
      const sy = ay + (by - ay) * t0;
      const ex = ax + (bx - ax) * t1;
      const ey = ay + (by - ay) * t1;
      if (out.length === 0) out.push([sx, sy]);
      out.push([ex, ey]);
    }
    acc = nextAcc;
    if (acc >= d1) break;
  }
  return out.length >= 2 ? { closed: false, pts: out } : null;
}

function trimIntervals(sPct, ePct, offsetDeg) {
  let s = sPct / 100;
  let e = ePct / 100;
  if (Math.abs(e - s) < 1e-5) return [];
  if (s > e) [s, e] = [e, s];
  if (e - s >= 0.9999) return [[0, 1]];
  const off = (((offsetDeg / 360) % 1) + 1) % 1;
  s += off;
  e += off;
  const intervals = [];
  if (s >= 1) {
    intervals.push([s - 1, Math.min(1, e - 1)]);
  } else if (e > 1) {
    intervals.push([s, 1], [0, e - 1]);
  } else {
    intervals.push([s, e]);
  }
  return intervals;
}

function applyTrimToPolylines(polylines, sPct, ePct, offsetDeg, mode) {
  const intervals = trimIntervals(sPct, ePct, offsetDeg);
  if (intervals.length === 0) return [];
  if (intervals.length === 1 && intervals[0][0] <= 1e-5 && intervals[0][1] >= 0.9999) {
    return polylines;
  }

  const out = [];
  if (mode === 2) {
    // Individually: trim across combined length of all subpaths
    const lengths = polylines.map((pl) => polylineLength(pl.pts));
    const total = lengths.reduce((a, b) => a + b, 0);
    if (total < 1e-5) return [];
    for (const [a, b] of intervals) {
      const startDist = a * total;
      const endDist = b * total;
      let cursor = 0;
      for (let idx = 0; idx < polylines.length; idx++) {
        const len = lengths[idx];
        const segStart = Math.max(0, startDist - cursor);
        const segEnd = Math.min(len, endDist - cursor);
        if (segEnd > segStart + 1e-5) {
          const sliced = slicePolyline(polylines[idx].pts, segStart, segEnd);
          if (sliced) out.push(sliced);
        }
        cursor += len;
      }
    }
  } else {
    // Simultaneously: trim each subpath independently
    for (const pl of polylines) {
      const len = polylineLength(pl.pts);
      if (len < 1e-5) continue;
      for (const [a, b] of intervals) {
        const sliced = slicePolyline(pl.pts, a * len, b * len);
        if (sliced) out.push(sliced);
      }
    }
  }
  return out;
}

function applyDashesToPolyline(pl, dashPattern, dashOffset) {
  if (!dashPattern || dashPattern.length === 0) return [pl];
  const totalPattern = dashPattern.reduce((a, b) => a + b, 0);
  if (totalPattern <= 1e-4) return [pl];

  const len = polylineLength(pl.pts);
  if (len <= 1e-4) return [];

  let phase = ((dashOffset % totalPattern) + totalPattern) % totalPattern;
  let patIdx = 0;
  while (phase >= dashPattern[patIdx]) {
    phase -= dashPattern[patIdx];
    patIdx = (patIdx + 1) % dashPattern.length;
  }

  const out = [];
  let cursor = 0;
  while (cursor < len - 1e-4) {
    const segLen = dashPattern[patIdx] - phase;
    phase = 0;
    const draw = patIdx % 2 === 0;
    const next = Math.min(len, cursor + segLen);
    if (draw && next > cursor + 1e-4) {
      const sliced = slicePolyline(pl.pts, cursor, next);
      if (sliced) out.push(sliced);
    }
    cursor = next;
    patIdx = (patIdx + 1) % dashPattern.length;
  }
  return out;
}

// --- Stroke Expansion (produces CW polygons safe for nonzero fill without self-intersection holes) ---

function pushArcFan(polys, cx, cy, r, a0, a1, ccw = false) {
  let diff = a1 - a0;
  if (ccw) {
    while (diff > 0) diff -= Math.PI * 2;
    while (diff < -Math.PI * 2) diff += Math.PI * 2;
  } else {
    while (diff < 0) diff += Math.PI * 2;
    while (diff > Math.PI * 2) diff -= Math.PI * 2;
  }
  const steps = Math.max(2, Math.min(16, Math.ceil(Math.abs(diff) * Math.max(2, r * 0.4))));
  const pts = [[cx, cy]];
  for (let i = 0; i <= steps; i++) {
    const ang = a0 + (diff * i) / steps;
    pts.push([cx + Math.cos(ang) * r, cy + Math.sin(ang) * r]);
  }
  if (ccw) pts.reverse();
  polys.push(pts);
}

function pushCWPoly(polys, pts) {
  let area = 0;
  for (let i = 0; i < pts.length; i++) {
    const p = pts[i];
    const q = pts[(i + 1) % pts.length];
    area += (q[0] - p[0]) * (q[1] + p[1]);
  }
  if (area > 0) pts.reverse();
  polys.push(pts);
}

function expandStroke(polylines, width, lineCap = 2, lineJoin = 2, miterLimit = 4, dashes = null, dashOffset = 0) {
  if (width <= 1e-4) return [];
  const hw = width * 0.5;
  const polys = [];

  const source = dashes ? polylines.flatMap((pl) => applyDashesToPolyline(pl, dashes, dashOffset)) : polylines;

  for (const pl of source) {
    // Deduplicate adjacent identical points
    const raw = pl.pts;
    const pts = [];
    for (let i = 0; i < raw.length; i++) {
      if (pts.length === 0 || Math.hypot(raw[i][0] - pts[pts.length - 1][0], raw[i][1] - pts[pts.length - 1][1]) > 1e-4) {
        pts.push(raw[i]);
      }
    }
    const closed = pl.closed && pts.length >= 3;
    if (closed && Math.hypot(pts[0][0] - pts[pts.length - 1][0], pts[0][1] - pts[pts.length - 1][1]) <= 1e-4) {
      pts.pop();
    }
    if (pts.length < 2) {
      if (pts.length === 1 && lineCap === 2) {
        pushArcFan(polys, pts[0][0], pts[0][1], hw, 0, Math.PI * 2, false);
      }
      continue;
    }

    const segCount = closed ? pts.length : pts.length - 1;
    const segs = [];
    for (let i = 0; i < segCount; i++) {
      const a = pts[i];
      const b = pts[(i + 1) % pts.length];
      const dx = b[0] - a[0];
      const dy = b[1] - a[1];
      const len = Math.hypot(dx, dy);
      if (len < 1e-5) continue;
      const ux = dx / len;
      const uy = dy / len;
      const nx = -uy * hw;
      const ny = ux * hw;
      segs.push({ a, b, ux, uy, nx, ny });
      // Emit segment rectangle (CW)
      pushCWPoly(polys, [
        [a[0] + nx, a[1] + ny],
        [b[0] + nx, b[1] + ny],
        [b[0] - nx, b[1] - ny],
        [a[0] - nx, a[1] - ny],
      ]);
    }
    if (segs.length === 0) continue;

    // Emit joins
    const joinCount = closed ? segs.length : segs.length - 1;
    for (let i = 0; i < joinCount; i++) {
      const s1 = segs[i];
      const s2 = segs[(i + 1) % segs.length];
      const vx = s1.b[0];
      const vy = s1.b[1];
      const cross = s1.ux * s2.uy - s1.uy * s2.ux;
      if (Math.abs(cross) < 1e-4) continue;

      if (lineJoin === 2) {
        // Round join
        const a0 = Math.atan2(cross > 0 ? -s1.ny : s1.ny, cross > 0 ? -s1.nx : s1.nx);
        const a1 = Math.atan2(cross > 0 ? -s2.ny : s2.ny, cross > 0 ? -s2.nx : s2.nx);
        pushArcFan(polys, vx, vy, hw, a0, a1, cross < 0);
      } else {
        const sign = cross > 0 ? -1 : 1;
        const p1 = [vx + sign * s1.nx, vy + sign * s1.ny];
        const p2 = [vx + sign * s2.nx, vy + sign * s2.ny];
        if (lineJoin === 1) {
          // Miter join
          const dot = s1.ux * s2.ux + s1.uy * s2.uy;
          const sinHalf = Math.sqrt(Math.max(1e-8, (1 + dot) * 0.5));
          if (1 / sinHalf <= miterLimit) {
            const denom = s1.ux * s2.uy - s1.uy * s2.ux;
            if (Math.abs(denom) > 1e-6) {
              const t = ((p2[0] - p1[0]) * s2.uy - (p2[1] - p1[1]) * s2.ux) / denom;
              const mx = p1[0] + t * s1.ux;
              const my = p1[1] + t * s1.uy;
              pushCWPoly(polys, [[vx, vy], p1, [mx, my], p2]);
              continue;
            }
          }
        }
        // Bevel fallback
        pushCWPoly(polys, [[vx, vy], p1, p2]);
      }
    }

    // Emit caps for open polylines
    if (!closed) {
      const first = segs[0];
      const last = segs[segs.length - 1];
      if (lineCap === 2) {
        const ang0 = Math.atan2(first.ny, first.nx);
        pushArcFan(polys, first.a[0], first.a[1], hw, ang0, ang0 + Math.PI, false);
        const ang1 = Math.atan2(-last.ny, -last.nx);
        pushArcFan(polys, last.b[0], last.b[1], hw, ang1, ang1 + Math.PI, false);
      } else if (lineCap === 3) {
        const ax = first.a[0], ay = first.a[1];
        pushCWPoly(polys, [
          [ax - first.ux * hw + first.nx, ay - first.uy * hw + first.ny],
          [ax + first.nx, ay + first.ny],
          [ax - first.nx, ay - first.ny],
          [ax - first.ux * hw - first.nx, ay - first.uy * hw - first.ny],
        ]);
        const bx = last.b[0], by = last.b[1];
        pushCWPoly(polys, [
          [bx + last.nx, by + last.ny],
          [bx + last.ux * hw + last.nx, by + last.uy * hw + last.ny],
          [bx + last.ux * hw - last.nx, by + last.uy * hw - last.ny],
          [bx - last.nx, by - last.ny],
        ]);
      }
    }
  }

  return polys;
}

// --- Gradient Paint Builder ---

function buildGradientLUT(stopsProp, colorCount, frame) {
  const arr = evalProp(stopsProp, frame, []);
  const lut = new Uint8Array(256 * 4);
  if (!Array.isArray(arr) || arr.length < 4 || colorCount <= 0) return lut;

  const colorStops = [];
  const maxC = Math.min(colorCount, Math.floor(arr.length / 4));
  for (let i = 0; i < maxC; i++) {
    colorStops.push([
      arr[i * 4],
      Math.max(0, Math.min(1, arr[i * 4 + 1])),
      Math.max(0, Math.min(1, arr[i * 4 + 2])),
      Math.max(0, Math.min(1, arr[i * 4 + 3])),
    ]);
  }
  colorStops.sort((a, b) => a[0] - b[0]);

  const alphaStops = [];
  const alphaStart = colorCount * 4;
  for (let i = alphaStart; i + 1 < arr.length; i += 2) {
    alphaStops.push([arr[i], Math.max(0, Math.min(1, arr[i + 1]))]);
  }
  alphaStops.sort((a, b) => a[0] - b[0]);

  for (let k = 0; k < 256; k++) {
    const t = k / 255;
    let r, g, b;
    if (t <= colorStops[0][0]) {
      [, r, g, b] = colorStops[0];
    } else if (t >= colorStops[colorStops.length - 1][0]) {
      [, r, g, b] = colorStops[colorStops.length - 1];
    } else {
      let idx = 0;
      while (idx < colorStops.length - 2 && colorStops[idx + 1][0] < t) idx++;
      const s0 = colorStops[idx];
      const s1 = colorStops[idx + 1];
      const f = s1[0] > s0[0] ? (t - s0[0]) / (s1[0] - s0[0]) : 0;
      r = s0[1] + (s1[1] - s0[1]) * f;
      g = s0[2] + (s1[2] - s0[2]) * f;
      b = s0[3] + (s1[3] - s0[3]) * f;
    }

    let a = 1;
    if (alphaStops.length > 0) {
      if (t <= alphaStops[0][0]) {
        a = alphaStops[0][1];
      } else if (t >= alphaStops[alphaStops.length - 1][0]) {
        a = alphaStops[alphaStops.length - 1][1];
      } else {
        let idx = 0;
        while (idx < alphaStops.length - 2 && alphaStops[idx + 1][0] < t) idx++;
        const a0 = alphaStops[idx];
        const a1 = alphaStops[idx + 1];
        const f = a1[0] > a0[0] ? (t - a0[0]) / (a1[0] - a0[0]) : 0;
        a = a0[1] + (a1[1] - a0[1]) * f;
      }
    }

    const base = k * 4;
    lut[base] = Math.round(r * 255);
    lut[base + 1] = Math.round(g * 255);
    lut[base + 2] = Math.round(b * 255);
    lut[base + 3] = Math.round(a * 255);
  }
  return lut;
}

function buildGradientPaint(item, frame, matrix, opacity) {
  const s = evalVec2(item.s, frame, [0, 0]);
  const e = evalVec2(item.e, frame, [1, 0]);
  const lut = buildGradientLUT(item.g?.k, item.g?.p || 2, frame);
  const inv = matInvert(matrix);
  const isRadial = item.t === 2;

  if (!isRadial) {
    const dx = e[0] - s[0];
    const dy = e[1] - s[1];
    const lenSq = dx * dx + dy * dy;
    return {
      kind: "linear",
      sx: s[0], sy: s[1], dx, dy,
      invLenSq: lenSq > 1e-8 ? 1 / lenSq : 0,
      inv, lut, opacity,
    };
  }

  const radius = Math.hypot(e[0] - s[0], e[1] - s[1]);
  const hPct = Math.max(-99, Math.min(99, evalScalar(item.h, frame, 0))) / 100;
  const hAng = (evalScalar(item.a, frame, 0) * DEG2RAD) + Math.atan2(e[1] - s[1], e[0] - s[0]);
  const fx = s[0] + Math.cos(hAng) * radius * hPct;
  const fy = s[1] + Math.sin(hAng) * radius * hPct;
  return {
    kind: "radial",
    cx: s[0], cy: s[1], fx, fy, radius: Math.max(1e-4, radius),
    inv, lut, opacity,
  };
}

// --- Analytic 4x-Subpixel Scanline Software Rasterizer ---

class SoftwareCanvas {
  constructor(width, height) {
    this.width = width;
    this.height = height;
    this.data = new Uint8ClampedArray(width * height * 4);
    this.cov = new Float32Array(width);
    this.xInts = new Float64Array(512);
    this.dInts = new Int8Array(512);
  }

  clear() {
    this.data.fill(0);
  }

  fillPolygons(polys, paint, fillRule = 1) {
    if (!polys || polys.length === 0) return;
    if (paint.opacity <= 0.001) return;

    const W = this.width;
    const H = this.height;

    // Collect non-horizontal edges & bounding box
    const edges = [];
    let minY = H;
    let maxY = 0;
    let minX = W;
    let maxX = 0;

    for (let p = 0; p < polys.length; p++) {
      const pts = polys[p];
      const n = pts.length;
      if (n < 3) continue;
      for (let i = 0; i < n; i++) {
        const a = pts[i];
        const b = pts[(i + 1) % n];
        let x0 = a[0], y0 = a[1], x1 = b[0], y1 = b[1];
        if (Math.abs(y1 - y0) < 1e-6) continue;
        let dir = 1;
        if (y0 > y1) {
          const tx = x0; x0 = x1; x1 = tx;
          const ty = y0; y0 = y1; y1 = ty;
          dir = -1;
        }
        if (y1 <= 0 || y0 >= H) continue;
        if (y0 < minY) minY = y0;
        if (y1 > maxY) maxY = y1;
        const exMin = x0 < x1 ? x0 : x1;
        const exMax = x0 > x1 ? x0 : x1;
        if (exMin < minX) minX = exMin;
        if (exMax > maxX) maxX = exMax;
        edges.push(x0, y0, y1, (x1 - x0) / (y1 - y0), dir);
      }
    }

    if (edges.length === 0) return;
    const rowStart = Math.max(0, Math.floor(minY));
    const rowEnd = Math.min(H - 1, Math.floor(maxY));
    const colStart = Math.max(0, Math.floor(minX));
    const colEnd = Math.min(W - 1, Math.ceil(maxX));
    if (rowStart > rowEnd || colStart > colEnd) return;

    const cov = this.cov;
    const data = this.data;
    const evenOdd = fillRule === 2;
    const edgeCount = edges.length / 5;
    const rowCount = rowEnd - rowStart + 1;

    // Bucket edges by starting row so each scanline only tests active edges
    const buckets = new Array(rowCount);
    for (let e = 0; e < edgeCount; e++) {
      const y0 = edges[e * 5 + 1];
      const r = Math.max(0, Math.floor(y0) - rowStart);
      if (r < rowCount) {
        if (!buckets[r]) buckets[r] = [e];
        else buckets[r].push(e);
      }
    }
    const active = [];

    for (let y = rowStart; y <= rowEnd; y++) {
      const b = buckets[y - rowStart];
      if (b) {
        for (let k = 0; k < b.length; k++) active.push(b[k]);
      }
      // Remove edges that ended above this pixel row
      for (let k = active.length - 1; k >= 0; k--) {
        if (edges[active[k] * 5 + 2] <= y) {
          active[k] = active[active.length - 1];
          active.pop();
        }
      }
      if (active.length < 2) continue;

      cov.fill(0, colStart, colEnd + 1);
      let rowHasCov = false;

      for (let sub = 0; sub < 4; sub++) {
        const sy = y + (sub + 0.5) * 0.25;
        let count = 0;

        for (let k = 0; k < active.length; k++) {
          const base = active[k] * 5;
          const y0 = edges[base + 1];
          const y1 = edges[base + 2];
          if (sy >= y0 && sy < y1) {
            if (count >= this.xInts.length) {
              const nextX = new Float64Array(this.xInts.length * 2);
              const nextD = new Int8Array(this.dInts.length * 2);
              nextX.set(this.xInts);
              nextD.set(this.dInts);
              this.xInts = nextX;
              this.dInts = nextD;
            }
            this.xInts[count] = edges[base] + (sy - y0) * edges[base + 3];
            this.dInts[count] = edges[base + 4];
            count++;
          }
        }
        if (count < 2) continue;

        // Insertion sort intersections by x
        const xs = this.xInts;
        const ds = this.dInts;
        for (let i = 1; i < count; i++) {
          const xv = xs[i];
          const dv = ds[i];
          let j = i - 1;
          while (j >= 0 && xs[j] > xv) {
            xs[j + 1] = xs[j];
            ds[j + 1] = ds[j];
            j--;
          }
          xs[j + 1] = xv;
          ds[j + 1] = dv;
        }

        let winding = 0;
        for (let i = 0; i < count - 1; i++) {
          winding += ds[i];
          const inside = evenOdd ? (winding & 1) !== 0 : winding !== 0;
          if (!inside) continue;
          let x0 = xs[i];
          let x1 = xs[i + 1];
          if (x1 <= 0 || x0 >= W || x1 <= x0) continue;
          if (x0 < 0) x0 = 0;
          if (x1 > W) x1 = W;

          rowHasCov = true;
          const ix0 = Math.floor(x0);
          const ix1 = Math.floor(x1);
          if (ix0 === ix1) {
            if (ix0 < W) cov[ix0] += (x1 - x0) * 0.25;
          } else {
            cov[ix0] += (ix0 + 1 - x0) * 0.25;
            const end = ix1 < W ? ix1 : W;
            for (let x = ix0 + 1; x < end; x++) cov[x] += 0.25;
            if (ix1 < W && x1 > ix1) cov[ix1] += (x1 - ix1) * 0.25;
          }
        }
      }

      if (!rowHasCov) continue;

      const rowOff = y * W * 4;
      if (paint.kind === "solid") {
        const sr = paint.r;
        const sg = paint.g;
        const sb = paint.b;
        const saBase = paint.opacity;
        for (let x = colStart; x <= colEnd; x++) {
          const c = cov[x];
          if (c <= 0) continue;
          const sa = saBase * (c > 1 ? 1 : c);
          if (sa <= 0) continue;
          const idx = rowOff + x * 4;
          const da = data[idx + 3] / 255;
          const outA = sa + da * (1 - sa);
          if (outA > 1e-6) {
            const invOutA = 1 / outA;
            const da1 = da * (1 - sa);
            data[idx] = (sr * sa + data[idx] * da1) * invOutA + 0.5;
            data[idx + 1] = (sg * sa + data[idx + 1] * da1) * invOutA + 0.5;
            data[idx + 2] = (sb * sa + data[idx + 2] * da1) * invOutA + 0.5;
            data[idx + 3] = outA * 255 + 0.5;
          }
        }
      } else {
        const inv = paint.inv;
        const lut = paint.lut;
        const py = y + 0.5;
        const isLinear = paint.kind === "linear";
        for (let x = colStart; x <= colEnd; x++) {
          const c = cov[x];
          if (c <= 0) continue;
          const px = x + 0.5;
          const lx = inv[0] * px + inv[2] * py + inv[4];
          const ly = inv[1] * px + inv[3] * py + inv[5];

          let t;
          if (isLinear) {
            t = ((lx - paint.sx) * paint.dx + (ly - paint.sy) * paint.dy) * paint.invLenSq;
          } else {
            const dx = lx - paint.fx;
            const dy = ly - paint.fy;
            const fcx = paint.cx - paint.fx;
            const fcy = paint.cy - paint.fy;
            if (fcx * fcx + fcy * fcy < 1e-6) {
              t = Math.hypot(dx, dy) / paint.radius;
            } else {
              const R = paint.radius;
              const qa = fcx * fcx + fcy * fcy - R * R;
              const qb = -2 * (dx * fcx + dy * fcy);
              const qc = dx * dx + dy * dy;
              const disc = qb * qb - 4 * qa * qc;
              if (disc >= 0 && Math.abs(qa) > 1e-8) {
                const sq = Math.sqrt(disc);
                const r1 = (-qb - sq) / (2 * qa);
                const r2 = (-qb + sq) / (2 * qa);
                t = r1 >= 0 && r2 >= 0 ? Math.min(r1, r2) : Math.max(r1, r2);
              } else {
                t = Math.hypot(lx - paint.cx, ly - paint.cy) / R;
              }
            }
          }
          if (t < 0) t = 0;
          else if (t > 1) t = 1;
          const li = ((t * 255) | 0) * 4;
          const sa = paint.opacity * (lut[li + 3] / 255) * (c > 1 ? 1 : c);
          if (sa <= 0) continue;
          const idx = rowOff + x * 4;
          const da = data[idx + 3] / 255;
          const outA = sa + da * (1 - sa);
          if (outA > 1e-6) {
            const invOutA = 1 / outA;
            const da1 = da * (1 - sa);
            data[idx] = (lut[li] * sa + data[idx] * da1) * invOutA + 0.5;
            data[idx + 1] = (lut[li + 1] * sa + data[idx + 1] * da1) * invOutA + 0.5;
            data[idx + 2] = (lut[li + 2] * sa + data[idx + 2] * da1) * invOutA + 0.5;
            data[idx + 3] = outA * 255 + 0.5;
          }
        }
      }
    }
  }

  compositeFrom(src, opacity = 1) {
    if (opacity <= 0.001) return;
    const dst = this.data;
    const s = src.data;
    const len = dst.length;
    for (let i = 0; i < len; i += 4) {
      const saRaw = s[i + 3];
      if (saRaw === 0) continue;
      const sa = (saRaw / 255) * opacity;
      const da = dst[i + 3] / 255;
      if (da === 0) {
        dst[i] = s[i];
        dst[i + 1] = s[i + 1];
        dst[i + 2] = s[i + 2];
        dst[i + 3] = sa * 255 + 0.5;
      } else {
        const outA = sa + da * (1 - sa);
        const invOutA = 1 / outA;
        const da1 = da * (1 - sa);
        dst[i] = (s[i] * sa + dst[i] * da1) * invOutA + 0.5;
        dst[i + 1] = (s[i + 1] * sa + dst[i + 1] * da1) * invOutA + 0.5;
        dst[i + 2] = (s[i + 2] * sa + dst[i + 2] * da1) * invOutA + 0.5;
        dst[i + 3] = outA * 255 + 0.5;
      }
    }
  }

  applyMatte(matteCanvas, matteType) {
    // matteType: 1 = alpha, 2 = alpha inverted, 3 = luma, 4 = luma inverted
    const d = this.data;
    const m = matteCanvas.data;
    const len = d.length;
    const useLuma = matteType === 3 || matteType === 4;
    const invert = matteType === 2 || matteType === 4;
    for (let i = 0; i < len; i += 4) {
      if (d[i + 3] === 0) continue;
      const ma = m[i + 3] / 255;
      let factor = useLuma
        ? ((0.299 * m[i] + 0.587 * m[i + 1] + 0.114 * m[i + 2]) / 255) * ma
        : ma;
      if (invert) factor = 1 - factor;
      d[i + 3] = d[i + 3] * factor + 0.5;
    }
  }
}

function transformPolys(polys, m) {
  return polys.map((pts) => pts.map(([x, y]) => matApply(m, x, y)));
}

function transformPolylines(polylines, m) {
  return polylines.map((pl) => ({
    closed: pl.closed,
    pts: pl.pts.map(([x, y]) => matApply(m, x, y)),
  }));
}

function parseHexColor(hex) {
  if (typeof hex !== "string") return [0, 0, 0];
  const clean = hex.replace(/^#/, "");
  if (clean.length === 3) {
    return [
      parseInt(clean[0] + clean[0], 16) || 0,
      parseInt(clean[1] + clean[1], 16) || 0,
      parseInt(clean[2] + clean[2], 16) || 0,
    ];
  }
  return [
    parseInt(clean.slice(0, 2), 16) || 0,
    parseInt(clean.slice(2, 4), 16) || 0,
    parseInt(clean.slice(4, 6), 16) || 0,
  ];
}

// --- Lottie Document Renderer ---

class LottieRenderer {
  constructor(json, targetSize = DEFAULT_TGS_SIZE) {
    this.json = json;
    this.srcW = json.w || 512;
    this.srcH = json.h || 512;
    this.fr = json.fr || 60;
    this.ip = json.ip || 0;
    this.op = json.op || 60;
    this.width = targetSize;
    this.height = targetSize;

    // Fit source into targetSize x targetSize preserving aspect ratio
    const scale = Math.min(targetSize / this.srcW, targetSize / this.srcH);
    const ox = (targetSize - this.srcW * scale) * 0.5;
    const oy = (targetSize - this.srcH * scale) * 0.5;
    this.rootMatrix = [scale, 0, 0, scale, ox, oy];

    this.assets = new Map();
    if (Array.isArray(json.assets)) {
      for (const a of json.assets) {
        if (a && a.id != null) this.assets.set(a.id, a);
      }
    }
    this.canvas = new SoftwareCanvas(targetSize, targetSize);
    this.pool = [];
  }

  borrowCanvas() {
    const c = this.pool.pop() || new SoftwareCanvas(this.width, this.height);
    c.clear();
    return c;
  }

  releaseCanvas(c) {
    if (this.pool.length < 12) this.pool.push(c);
  }

  renderFrame(frame) {
    this.canvas.clear();
    this.renderLayers(this.json.layers || [], frame, this.rootMatrix, this.canvas, 1, 0);
    return this.canvas.data;
  }

  computeLayerMatrix(layer, byInd, frame, visited = new Set()) {
    const { matrix: local, opacity } = evalTransformMatrix(layer.ks, frame, layer.ao === 1);
    if (layer.parent != null && byInd.has(layer.parent) && !visited.has(layer.parent)) {
      visited.add(layer.parent);
      const parentRes = this.computeLayerMatrix(byInd.get(layer.parent), byInd, frame, visited);
      return { matrix: matMul(parentRes.matrix, local), opacity };
    }
    return { matrix: local, opacity };
  }

  renderLayers(layers, frame, parentMatrix, targetCanvas, parentOpacity, depth) {
    if (depth > 8 || !Array.isArray(layers) || layers.length === 0) return;

    const byInd = new Map();
    for (const l of layers) {
      if (l && l.ind != null) byInd.set(l.ind, l);
    }

    // Identify matte source layers so they aren't drawn normally
    const matteSourceIndices = new Set();
    for (let i = 0; i < layers.length; i++) {
      const l = layers[i];
      if (!l) continue;
      if (l.td) matteSourceIndices.add(i);
      if (l.tt > 0) {
        if (l.tp != null) {
          const mIdx = layers.findIndex((x) => x && x.ind === l.tp);
          if (mIdx >= 0) matteSourceIndices.add(mIdx);
        } else if (i > 0) {
          matteSourceIndices.add(i - 1);
        }
      }
    }

    // Painter's order: bottom-to-top (end of array to index 0)
    for (let i = layers.length - 1; i >= 0; i--) {
      const layer = layers[i];
      if (!layer || layer.hd || matteSourceIndices.has(i)) continue;
      if (layer.ty === 3) continue; // Null layer (transform only)
      const ip = layer.ip ?? -Infinity;
      const op = layer.op ?? Infinity;
      if (frame < ip || frame >= op) continue;

      const { matrix: layerLocal, opacity: layerOpacity } = this.computeLayerMatrix(layer, byInd, frame);
      const effOpacity = layerOpacity * parentOpacity;
      if (effOpacity <= 0.001) continue;

      const matrix = matMul(parentMatrix, layerLocal);
      const hasMasks = Array.isArray(layer.masksProperties) && layer.masksProperties.some((m) => m && m.mode !== "n");
      const hasMatte = layer.tt > 0;
      const needsOffscreen = hasMasks || hasMatte || layerOpacity < 0.999;

      if (!needsOffscreen) {
        this.drawLayerContent(layer, frame, matrix, targetCanvas, parentOpacity, depth);
      } else {
        const off = this.borrowCanvas();
        try {
          this.drawLayerContent(layer, frame, matrix, off, 1, depth);

          if (hasMasks) {
            this.applyLayerMasks(layer.masksProperties, frame, matrix, off);
          }

          if (hasMatte) {
            const matteLayer =
              layer.tp != null ? byInd.get(layer.tp) : i > 0 ? layers[i - 1] : null;
            if (matteLayer && !matteLayer.hd) {
              const matteCanvas = this.borrowCanvas();
              try {
                const { matrix: mLocal, opacity: mOp } = this.computeLayerMatrix(matteLayer, byInd, frame);
                this.drawLayerContent(matteLayer, frame, matMul(parentMatrix, mLocal), matteCanvas, mOp, depth + 1);
                off.applyMatte(matteCanvas, layer.tt);
              } finally {
                this.releaseCanvas(matteCanvas);
              }
            }
          }

          targetCanvas.compositeFrom(off, effOpacity);
        } finally {
          this.releaseCanvas(off);
        }
      }
    }
  }

  applyLayerMasks(masks, frame, matrix, layerCanvas) {
    const W = this.width;
    const H = this.height;
    const acc = new Float32Array(W * H);
    let initialized = false;

    for (const mask of masks) {
      if (!mask || mask.mode === "n") continue;
      const shape = evalShape(mask.pt, frame);
      if (!shape) continue;
      const pl = bezierShapeToPolyline(shape);
      if (!pl || pl.pts.length < 3) continue;
      const maskOp = Math.max(0, Math.min(1, evalScalar(mask.o, frame, 100) / 100));
      const inv = Boolean(mask.inv);

      const mCanvas = this.borrowCanvas();
      try {
        mCanvas.fillPolygons(
          [pl.pts.map(([x, y]) => matApply(matrix, x, y))],
          { kind: "solid", r: 255, g: 255, b: 255, opacity: 1 },
          1,
        );
        const mData = mCanvas.data;
        const mode = mask.mode || "a";

        if (!initialized) {
          initialized = true;
          if (mode === "s") {
            acc.fill(1);
            for (let p = 0; p < W * H; p++) {
              let v = mData[p * 4 + 3] / 255;
              if (inv) v = 1 - v;
              acc[p] = Math.max(0, 1 - v * maskOp);
            }
          } else {
            for (let p = 0; p < W * H; p++) {
              let v = mData[p * 4 + 3] / 255;
              if (inv) v = 1 - v;
              acc[p] = v * maskOp;
            }
          }
        } else if (mode === "s") {
          for (let p = 0; p < W * H; p++) {
            let v = mData[p * 4 + 3] / 255;
            if (inv) v = 1 - v;
            acc[p] = Math.max(0, acc[p] - v * maskOp);
          }
        } else if (mode === "i") {
          for (let p = 0; p < W * H; p++) {
            let v = mData[p * 4 + 3] / 255;
            if (inv) v = 1 - v;
            acc[p] = Math.min(acc[p], v * maskOp);
          }
        } else {
          // Add ("a")
          for (let p = 0; p < W * H; p++) {
            let v = mData[p * 4 + 3] / 255;
            if (inv) v = 1 - v;
            acc[p] = Math.min(1, acc[p] + v * maskOp);
          }
        }
      } finally {
        this.releaseCanvas(mCanvas);
      }
    }

    if (initialized) {
      const d = layerCanvas.data;
      for (let p = 0; p < W * H; p++) {
        const aIdx = p * 4 + 3;
        if (d[aIdx] > 0) d[aIdx] = d[aIdx] * acc[p] + 0.5;
      }
    }
  }

  drawLayerContent(layer, frame, matrix, canvas, opacity, depth) {
    if (layer.ty === 4) {
      // Shape layer
      this.renderShapeItems(layer.shapes || [], frame, matrix, canvas, opacity, [], 0);
    } else if (layer.ty === 0) {
      // Precomposition layer
      const asset = this.assets.get(layer.refId);
      if (!asset || !Array.isArray(asset.layers)) return;
      const st = layer.st || 0;
      const sr = layer.sr || 1;
      const compFrame = layer.tm != null ? evalScalar(layer.tm, frame, 0) * this.fr : (frame - st) / sr;
      this.renderLayers(asset.layers, compFrame, matrix, canvas, opacity, depth + 1);
    } else if (layer.ty === 1) {
      // Solid color layer
      const sw = layer.sw || this.srcW;
      const sh = layer.sh || this.srcH;
      const [r, g, b] = parseHexColor(layer.sc || "#000000");
      const quad = [
        matApply(matrix, 0, 0),
        matApply(matrix, sw, 0),
        matApply(matrix, sw, sh),
        matApply(matrix, 0, sh),
      ];
      canvas.fillPolygons([quad], { kind: "solid", r, g, b, opacity }, 1);
    }
  }

  // Evaluates a Lottie shape item array, returning collected raw shapes (in parent space)
  // while painting styles in After Effects reverse order.
  renderShapeItems(items, frame, matrix, canvas, opacity, inheritedModifiers, depth) {
    if (depth > 10 || !Array.isArray(items) || items.length === 0) return [];

    // Check for group transform (`tr`) and repeater (`rp`)
    let trItem = null;
    let rpItem = null;
    for (let i = items.length - 1; i >= 0; i--) {
      const it = items[i];
      if (!it || it.hd) continue;
      if (it.ty === "tr" && !trItem) trItem = it;
      else if (it.ty === "rp" && !rpItem) rpItem = it;
    }

    let localMatrix = matIdentity();
    let groupOpacity = 1;
    if (trItem) {
      const res = evalTransformMatrix(trItem, frame);
      localMatrix = res.matrix;
      groupOpacity = res.opacity;
    }

    const combinedMatrix = matMul(matrix, localMatrix);
    const effOpacity = opacity * groupOpacity;
    if (effOpacity <= 0.001) return [];

    // Handle Repeater (`rp`) by rendering copies with cumulative repeater transform
    if (rpItem) {
      const copies = Math.max(0, Math.min(64, Math.ceil(evalScalar(rpItem.c, frame, 1))));
      if (copies === 0) return [];
      const offset = evalScalar(rpItem.o, frame, 0);
      const so = evalScalar(rpItem.tr?.so, frame, 100) / 100;
      const eo = evalScalar(rpItem.tr?.eo, frame, 100) / 100;
      const above = rpItem.m === 2;
      const filtered = items.filter((it) => it !== rpItem && it !== trItem);
      const allBubbled = [];

      for (let idx = 0; idx < copies; idx++) {
        const copyIndex = above ? idx : copies - 1 - idx;
        const mult = copyIndex + offset;
        const copyOp = copies > 1 ? so + ((eo - so) * copyIndex) / (copies - 1) : so;
        const copyMat = this.evalRepeaterMatrix(rpItem.tr, frame, mult);
        const m = matMul(combinedMatrix, copyMat);
        const res = this.renderShapeItemsNoRp(
          filtered, frame, m, canvas, effOpacity * Math.max(0, Math.min(1, copyOp)), inheritedModifiers, depth + 1,
        );
        for (const s of res) allBubbled.push({ ...s, pts: s.pts.map(([x, y]) => matApply(localMatrix, x, y)) });
      }
      return allBubbled;
    }

    const filtered = trItem ? items.filter((it) => it !== trItem) : items;
    const bubbled = this.renderShapeItemsNoRp(
      filtered, frame, combinedMatrix, canvas, effOpacity, inheritedModifiers, depth,
    );

    if (!trItem) return bubbled;
    return bubbled.map((pl) => ({
      closed: pl.closed,
      pts: pl.pts.map(([x, y]) => matApply(localMatrix, x, y)),
    }));
  }

  evalRepeaterMatrix(tr, frame, mult) {
    if (!tr || mult === 0) return matIdentity();
    const a = evalVec2(tr.a, frame, [0, 0]);
    const p = evalVec2(tr.p, frame, [0, 0]);
    const s = evalVec2(tr.s, frame, [100, 100]);
    const r = evalScalar(tr.r, frame, 0);
    const sx = Math.pow(s[0] / 100, mult);
    const sy = Math.pow(s[1] / 100, mult);
    let m = matTranslate(p[0] * mult, p[1] * mult);
    if (r * mult) m = matMul(m, matRotate(r * mult * DEG2RAD));
    if (sx !== 1 || sy !== 1) m = matMul(m, matScale(sx, sy));
    if (a[0] || a[1]) m = matMul(m, matTranslate(-a[0], -a[1]));
    return m;
  }

  renderShapeItemsNoRp(items, frame, matrix, canvas, opacity, inheritedModifiers, depth) {
    // Collect modifiers in this group that affect preceding geometry
    const localModifiers = [...inheritedModifiers];
    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      if (!it || it.hd) continue;
      if (it.ty === "tm" || it.ty === "rd") {
        localModifiers.push({ item: it, index: i });
      }
    }

    // Forward pass: build geometry & record which geometry precedes each style/group
    const currentPolylines = [];
    const drawList = [];

    const modifiersAfter = (itemIdx) => [
      ...inheritedModifiers,
      ...localModifiers.filter((m) => m.index != null && m.index > itemIdx).map((m) => m.item),
    ];

    const buildRoundedPolyline = (rawShape, mods) => {
      if (!rawShape) return null;
      let shape = rawShape;
      for (const mod of mods) {
        if (mod.ty === "rd") {
          const r = evalScalar(mod.r, frame, 0);
          if (r > 0) shape = applyRoundCornersToShape(shape, r);
        }
      }
      return bezierShapeToPolyline(shape);
    };

    const applyInheritedTrims = (polylines, mods) => {
      let pls = polylines;
      for (const mod of mods) {
        if (mod.ty === "tm") {
          const s = evalScalar(mod.s, frame, 0);
          const e = evalScalar(mod.e, frame, 100);
          const o = evalScalar(mod.o, frame, 0);
          pls = applyTrimToPolylines(pls, s, e, o, mod.m || 1);
        }
      }
      return pls;
    };

    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      if (!it || it.hd) continue;

      if (it.ty === "sh" || it.ty === "rc" || it.ty === "el" || it.ty === "sr") {
        let raw = null;
        if (it.ty === "sh") raw = evalShape(it.ks, frame);
        else if (it.ty === "rc") raw = buildRectShape(it, frame);
        else if (it.ty === "el") raw = buildEllipseShape(it, frame);
        else if (it.ty === "sr") raw = buildPolystarShape(it, frame);
        const pl = buildRoundedPolyline(raw, modifiersAfter(i));
        if (pl) {
          for (const p of applyInheritedTrims([pl], inheritedModifiers)) {
            currentPolylines.push(p);
          }
        }
      } else if (it.ty === "tm") {
        // Trim all geometry collected so far in this group (supports m=1 simultaneous & m=2 individually)
        const s = evalScalar(it.s, frame, 0);
        const e = evalScalar(it.e, frame, 100);
        const o = evalScalar(it.o, frame, 0);
        const trimmed = applyTrimToPolylines(currentPolylines, s, e, o, it.m || 1);
        currentPolylines.length = 0;
        for (const p of trimmed) currentPolylines.push(p);
      } else if (it.ty === "gr") {
        const subMods = modifiersAfter(i);
        drawList.push({ kind: "group", item: it, mods: subMods, index: i });
        // Also collect sub-group's geometry for any outer styles below this group
        const subGeoms = this.collectGroupGeometry(it, frame, subMods, depth + 1);
        for (const pl of subGeoms) currentPolylines.push(pl);
      } else if (it.ty === "fl" || it.ty === "st" || it.ty === "gf" || it.ty === "gs") {
        // Style applies to all geometry preceding it in this group
        const snapshot = currentPolylines.slice();
        drawList.push({ kind: "style", item: it, polylines: snapshot, index: i });
      }
    }

    // Paint pass: reverse order (bottom-to-top in After Effects stack)
    for (let i = drawList.length - 1; i >= 0; i--) {
      const entry = drawList[i];
      if (entry.kind === "group") {
        this.renderShapeItems(entry.item.it || [], frame, matrix, canvas, opacity, entry.mods, depth + 1);
      } else if (entry.kind === "style") {
        this.paintStyle(entry.item, entry.polylines, frame, matrix, canvas, opacity);
      }
    }

    return currentPolylines;
  }

  collectGroupGeometry(grItem, frame, inheritedModifiers, depth) {
    if (depth > 10 || !Array.isArray(grItem.it)) return [];
    const items = grItem.it;
    let trItem = null;
    for (let i = items.length - 1; i >= 0; i--) {
      if (items[i] && !items[i].hd && items[i].ty === "tr") {
        trItem = items[i];
        break;
      }
    }
    const localMatrix = trItem ? evalTransformMatrix(trItem, frame).matrix : matIdentity();

    const localMods = [];
    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      if (it && !it.hd && (it.ty === "tm" || it.ty === "rd")) localMods.push({ item: it, index: i });
    }
    const modsAfter = (idx) => [
      ...inheritedModifiers,
      ...localMods.filter((m) => m.index > idx).map((m) => m.item),
    ];

    const out = [];
    for (let i = 0; i < items.length; i++) {
      const it = items[i];
      if (!it || it.hd) continue;
      if (it.ty === "sh" || it.ty === "rc" || it.ty === "el" || it.ty === "sr") {
        let raw = null;
        if (it.ty === "sh") raw = evalShape(it.ks, frame);
        else if (it.ty === "rc") raw = buildRectShape(it, frame);
        else if (it.ty === "el") raw = buildEllipseShape(it, frame);
        else if (it.ty === "sr") raw = buildPolystarShape(it, frame);
        if (!raw) continue;
        const mods = modsAfter(i);
        let shape = raw;
        for (const mod of mods) {
          if (mod.ty === "rd") {
            const r = evalScalar(mod.r, frame, 0);
            if (r > 0) shape = applyRoundCornersToShape(shape, r);
          }
        }
        const pl = bezierShapeToPolyline(shape);
        if (!pl) continue;
        let pls = [pl];
        for (const mod of mods) {
          if (mod.ty === "tm") {
            pls = applyTrimToPolylines(
              pls,
              evalScalar(mod.s, frame, 0),
              evalScalar(mod.e, frame, 100),
              evalScalar(mod.o, frame, 0),
              mod.m || 1,
            );
          }
        }
        for (const p of pls) out.push(p);
      } else if (it.ty === "gr") {
        for (const p of this.collectGroupGeometry(it, frame, modsAfter(i), depth + 1)) {
          out.push(p);
        }
      }
    }

    return trItem ? transformPolylines(out, localMatrix) : out;
  }

  paintStyle(style, polylines, frame, matrix, canvas, parentOpacity) {
    if (!polylines || polylines.length === 0) return;
    const styleOpacity = Math.max(0, Math.min(1, evalScalar(style.o, frame, 100) / 100)) * parentOpacity;
    if (styleOpacity <= 0.001) return;

    if (style.ty === "fl" || style.ty === "gf") {
      const polys = polylines.map((pl) => pl.pts.map(([x, y]) => matApply(matrix, x, y)));
      const fillRule = style.r === 2 ? 2 : 1;
      if (style.ty === "fl") {
        const [r, g, b, ca] = evalColor(style.c, frame);
        canvas.fillPolygons(polys, { kind: "solid", r, g, b, opacity: styleOpacity * ca }, fillRule);
      } else {
        const paint = buildGradientPaint(style, frame, matrix, styleOpacity);
        canvas.fillPolygons(polys, paint, fillRule);
      }
    } else if (style.ty === "st" || style.ty === "gs") {
      const width = evalScalar(style.w, frame, 0);
      if (width <= 1e-4) return;
      let dashes = null;
      let dashOffset = 0;
      if (Array.isArray(style.d) && style.d.length > 0) {
        const pattern = [];
        for (const d of style.d) {
          if (!d) continue;
          const val = evalScalar(d.v, frame, 0);
          if (d.n === "o") dashOffset = val;
          else pattern.push(Math.max(0, val));
        }
        if (pattern.length === 1) pattern.push(pattern[0]);
        if (pattern.length > 0 && pattern.some((x) => x > 0)) dashes = pattern;
      }

      const localStrokePolys = expandStroke(
        polylines,
        width,
        style.lc || 2,
        style.lj || 2,
        style.ml || 4,
        dashes,
        dashOffset,
      );
      if (localStrokePolys.length === 0) return;
      const worldPolys = transformPolys(localStrokePolys, matrix);

      if (style.ty === "st") {
        const [r, g, b, ca] = evalColor(style.c, frame);
        canvas.fillPolygons(worldPolys, { kind: "solid", r, g, b, opacity: styleOpacity * ca }, 1);
      } else {
        const paint = buildGradientPaint(style, frame, matrix, styleOpacity);
        canvas.fillPolygons(worldPolys, paint, 1);
      }
    }
  }
}

/**
 * Decompresses a .tgs (gzipped Lottie JSON) or raw Lottie JSON buffer into an object.
 */
function parseTgsBuffer(tgsBuffer) {
  const buf = Buffer.isBuffer(tgsBuffer) ? tgsBuffer : Buffer.from(tgsBuffer);
  const isGzip = buf.length >= 2 && buf[0] === 0x1f && buf[1] === 0x8b;
  const jsonText = isGzip ? zlib.gunzipSync(buf).toString("utf8") : buf.toString("utf8");
  return JSON.parse(jsonText);
}

/**
 * Encodes an array of pre-rendered RGBA frame buffers into an animated WebP file via FFmpeg.
 * Prefers `libwebp_anim` (inter-frame delta compression) and falls back to `libwebp`.
 */
async function encodeFramesToWebp(frames, width, height, outputPath, { fps, quality, outSize = 512 }) {
  const codecCandidates = frames.length > 1 ? ["libwebp_anim", "libwebp"] : ["libwebp"];
  let lastErr;

  for (const codec of codecCandidates) {
    const args = [
      "-y",
      "-f", "rawvideo",
      "-pix_fmt", "rgba",
      "-s", `${width}x${height}`,
      "-r", String(fps),
      "-i", "pipe:0",
      "-vf", `scale=${outSize}:${outSize}:flags=lanczos`,
      "-vcodec", codec,
      "-lossless", "0",
      "-q:v", String(quality),
      "-compression_level", "3",
      "-preset", "default",
      "-loop", "0",
      "-an",
      "-vsync", "0",
      outputPath,
    ];

    try {
      const proc = spawn(FFMPEG_BIN, args, { stdio: ["pipe", "ignore", "pipe"] });
      let stderr = "";
      proc.stderr.on("data", (chunk) => {
        stderr = (stderr + chunk.toString("utf8")).slice(-800);
      });

      const exited = new Promise((resolve, reject) => {
        proc.on("error", reject);
        proc.on("close", (code) => {
          if (code === 0) resolve();
          else reject(new Error(`ffmpeg ${codec} exited ${code}: ${stderr.trim()}`));
        });
      });

      const writeFrame = (buf) =>
        new Promise((resolve, reject) => {
          if (proc.stdin.destroyed) return resolve();
          const ok = proc.stdin.write(buf, (err) => (err ? reject(err) : undefined));
          if (ok) resolve();
          else proc.stdin.once("drain", resolve);
        });

      proc.stdin.on("error", () => {});
      try {
        for (const frameBuf of frames) {
          await writeFrame(frameBuf);
        }
      } finally {
        proc.stdin.end();
      }

      await exited;
      return await fs.readFile(outputPath);
    } catch (err) {
      lastErr = err;
    }
  }
  throw lastErr;
}

/**
 * JS-native TGS (Telegram Animated Sticker) to Animated WebP converter.
 * Renders Lottie vectors once in pure JS and encodes RGBA frames into animated WebP,
 * automatically stepping down quality/fps if the WebP exceeds WhatsApp's 500KB target.
 */
async function convertTgsToWebp(tgsBuffer, tempDir, options = {}) {
  const json = parseTgsBuffer(tgsBuffer);
  const renderSize = options.renderSize || DEFAULT_TGS_SIZE;
  const renderer = new LottieRenderer(json, renderSize);
  const baseFps = Math.min(options.fps || DEFAULT_TGS_FPS, Math.max(1, Math.round(renderer.fr)));
  const totalSrcFrames = Math.max(1, renderer.op - renderer.ip);
  const durationSec = Math.min(3.5, Math.max(0.1, totalSrcFrames / renderer.fr));
  const frameCount = Math.max(1, Math.min(60, Math.round(durationSec * baseFps)));

  // Render all frames once so quality/fps retries do zero re-rendering
  const renderedFrames = new Array(frameCount);
  for (let i = 0; i < frameCount; i++) {
    const t = frameCount > 1 ? i / frameCount : 0;
    const srcFrame = renderer.ip + t * totalSrcFrames;
    renderedFrames[i] = Buffer.from(renderer.renderFrame(srcFrame));
  }

  const steps = [
    { fps: baseFps, quality: options.quality ?? 72, stride: 1 },
    { fps: baseFps, quality: 55, stride: 1 },
    { fps: Math.max(8, Math.round(baseFps * 0.75)), quality: 40, stride: 4 / 3 },
  ];

  const id = crypto.randomUUID();
  const outputPath = path.join(tempDir, `${id}.webp`);
  let bestBuffer = null;

  try {
    for (const step of steps) {
      const framesForStep =
        step.stride === 1 || renderedFrames.length <= 2
          ? renderedFrames
          : renderedFrames.filter((_, idx) => Math.floor(idx / step.stride) !== Math.floor((idx - 1) / step.stride));
      const webpBuf = await encodeFramesToWebp(
        framesForStep,
        renderer.width,
        renderer.height,
        outputPath,
        { fps: step.fps, quality: step.quality, outSize: options.outSize || 512 },
      );
      if (!bestBuffer || webpBuf.length < bestBuffer.length) {
        bestBuffer = webpBuf;
      }
      if (webpBuf.length <= MAX_ANIMATED_TARGET_BYTES) break;
    }
    return bestBuffer;
  } finally {
    await fs.unlink(outputPath).catch(() => {});
  }
}

// =================================================================
//                IMAGE & VIDEO STICKER CONVERTERS
// =================================================================

function spawnFfmpeg(args, inputBuffer = null) {
  return new Promise((resolve, reject) => {
    const proc = spawn(FFMPEG_BIN, args, {
      stdio: [inputBuffer ? "pipe" : "ignore", "ignore", "pipe"],
    });
    let stderr = "";
    proc.stderr.on("data", (d) => {
      stderr = (stderr + d.toString("utf8")).slice(-800);
    });
    proc.on("error", reject);
    proc.on("close", (code) => {
      if (code === 0) resolve();
      else reject(new Error(`ffmpeg exited ${code}: ${stderr.trim()}`));
    });
    if (inputBuffer) {
      proc.stdin.on("error", () => {});
      proc.stdin.end(inputBuffer);
    }
  });
}

const STATIC_FILTER =
  "scale=512:512:flags=lanczos:force_original_aspect_ratio=decrease,format=rgba,pad=512:512:(ow-iw)/2:(oh-ih)/2:color=#00000000,setsar=1";

/**
 * Convert static image buffer (webp/png/jpg) to 512x512 WebP using FFmpeg (no ImageMagick needed).
 * Tries the highest quality first and steps down only if the result exceeds WhatsApp's size limit.
 */
async function convertImageToWebp(imageBuffer, tempDir, ext = "png") {
  const id = crypto.randomUUID();
  const inPath = path.join(tempDir, `${id}.${ext}`);
  const outPath = path.join(tempDir, `${id}_out.webp`);
  try {
    await fs.writeFile(inPath, imageBuffer);
    let bestBuffer = null;
    for (const quality of [90, 82, 72]) {
      await spawnFfmpeg([
        "-y",
        "-i", inPath,
        "-vf", STATIC_FILTER,
        "-vcodec", "libwebp",
        "-lossless", "0",
        "-q:v", String(quality),
        "-compression_level", "6",
        outPath,
      ]);
      const buf = await fs.readFile(outPath);
      bestBuffer = buf;
      if (buf.length <= MAX_STATIC_BYTES) break;
    }
    return bestBuffer;
  } finally {
    await fs.unlink(inPath).catch(() => {});
    await fs.unlink(outPath).catch(() => {});
  }
}

/**
 * Convert Telegram video sticker (.webm/.mp4) to 512x512 animated WebP using FFmpeg.
 */
async function convertVideoToWebp(videoBuffer, tempDir, ext = "webm") {
  const id = crypto.randomUUID();
  const inPath = path.join(tempDir, `${id}.${ext}`);
  const outPath = path.join(tempDir, `${id}_out.webp`);

  const steps = [
    { fps: 24, q: 68 },
    { fps: 20, q: 50 },
    { fps: 15, q: 32 },
  ];

  try {
    await fs.writeFile(inPath, videoBuffer);
    let bestBuffer = null;

    for (const step of steps) {
      const vf = `scale=512:512:flags=lanczos:force_original_aspect_ratio=decrease,format=rgba,pad=512:512:(ow-iw)/2:(oh-ih)/2:color=#00000000,setsar=1,fps=${step.fps}`;
      const runWithCodec = async (codec) => {
        const baseOut = [
          "-vf", vf,
          "-vcodec", codec,
          "-lossless", "0",
          "-q:v", String(step.q),
          "-compression_level", "3",
          "-loop", "0",
          "-t", "3",
          "-an",
          outPath,
        ];
        if (ext === "webm") {
          // libvpx-vp9 preserves transparency (yuva420p) on Telegram VP9 WebM stickers
          try {
            await spawnFfmpeg(["-y", "-c:v", "libvpx-vp9", "-i", inPath, ...baseOut]);
          } catch {
            await spawnFfmpeg(["-y", "-i", inPath, ...baseOut]);
          }
        } else {
          await spawnFfmpeg(["-y", "-i", inPath, ...baseOut]);
        }
      };

      try {
        await runWithCodec("libwebp_anim");
      } catch {
        await runWithCodec("libwebp");
      }

      const buf = await fs.readFile(outPath);
      if (!bestBuffer || buf.length < bestBuffer.length) bestBuffer = buf;
      if (buf.length <= MAX_ANIMATED_TARGET_BYTES) break;
    }

    return bestBuffer;
  } finally {
    await fs.unlink(inPath).catch(() => {});
    await fs.unlink(outPath).catch(() => {});
  }
}

/**
 * Extract a crisp static 252x252 WebP tray icon thumbnail from a sticker buffer.
 */
async function buildTrayThumbnail(stickerBuffer, isAnimated, tempDir) {
  const id = crypto.randomUUID();
  const inPath = path.join(tempDir, `tray_in_${id}.webp`);
  const outPath = path.join(tempDir, `tray_out_${id}.webp`);
  try {
    if (!isAnimated) {
      await fs.writeFile(inPath, stickerBuffer);
      await spawnFfmpeg([
        "-y",
        "-i", inPath,
        "-vf", "scale=252:252:flags=lanczos:force_original_aspect_ratio=decrease,format=rgba,pad=252:252:(ow-iw)/2:(oh-ih)/2:color=#00000000,setsar=1",
        "-vcodec", "libwebp",
        "-lossless", "0",
        "-q:v", "75",
        outPath,
      ]);
      return await fs.readFile(outPath);
    }
    // Animated WebP: decode first frame via node-webpmux so FFmpeg doesn't fail on ANIM chunks
    await WebP.Image.initLib();
    const img = new WebP.Image();
    await img.load(stickerBuffer);
    if (img.hasAnim && img.frames?.length > 0) {
      const frameRgba = await img.getFrameData(0);
      const fr = img.frames[0];
      await spawnFfmpeg(
        [
          "-y",
          "-f", "rawvideo",
          "-pix_fmt", "rgba",
          "-s", `${fr.width}x${fr.height}`,
          "-i", "pipe:0",
          "-vf", "scale=252:252:flags=lanczos:force_original_aspect_ratio=decrease,format=rgba,pad=252:252:(ow-iw)/2:(oh-ih)/2:color=#00000000,setsar=1",
          "-vcodec", "libwebp",
          "-lossless", "0",
          "-q:v", "75",
          outPath,
        ],
        Buffer.from(frameRgba),
      );
      return await fs.readFile(outPath);
    }
  } catch {
    // Fall back to original sticker buffer if thumbnail extraction fails
  } finally {
    await fs.unlink(inPath).catch(() => {});
    await fs.unlink(outPath).catch(() => {});
  }
  return stickerBuffer;
}

// =================================================================
//                     EXIF & PACK HELPERS
// =================================================================

async function addExif(webpBuffer, exifData) {
  const img = new WebP.Image();
  const jsonBuffer = Buffer.from(JSON.stringify(exifData), "utf8");
  const exifHeader = Buffer.from([
    0x49, 0x49, 0x2a, 0x00, 0x08, 0x00, 0x00, 0x00, 0x01, 0x00, 0x41, 0x57,
    0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x16, 0x00, 0x00, 0x00,
  ]);
  const exifBuffer = Buffer.concat([exifHeader, jsonBuffer]);
  exifBuffer.writeUInt32LE(jsonBuffer.length, 14);

  await img.load(webpBuffer);
  img.exif = exifBuffer;
  return await img.save(null);
}

/**
 * Splits items into packs of at most MAX_PACK_SIZE, rebalancing so the final
 * pack has at least MIN_PACK_SIZE stickers when multiple packs are needed.
 */
function calculateSplits(totalItems) {
  const packs = [];
  let remaining = totalItems;
  let currentIndex = 0;

  while (remaining > 0) {
    const count = Math.min(remaining, MAX_PACK_SIZE);
    packs.push({ start: currentIndex, count });
    currentIndex += count;
    remaining -= count;
  }

  if (packs.length > 1) {
    const lastPack = packs[packs.length - 1];
    if (lastPack.count < MIN_PACK_SIZE) {
      const deficit = MIN_PACK_SIZE - lastPack.count;
      const prevPack = packs[packs.length - 2];
      prevPack.count -= deficit;
      lastPack.start -= deficit;
      lastPack.count += deficit;
    }
  }

  return packs;
}

/**
 * Extracts a Telegram sticker/emoji pack short name from a URL or text.
 */
function extractPackName(input) {
  if (!input || typeof input !== "string") return null;
  const match = input.match(/(?:https?:\/\/)?(?:t\.me|telegram\.me|telegram\.dog)\/(?:addstickers|addemoji)\/([a-zA-Z0-9_]+)/i);
  return match ? match[1] : null;
}

/**
 * Parses an optional inline pack override from the text following the Telegram link.
 * Format: "packname" or "packname;author" (same separator as STICKER_DATA).
 * Returns null when no override text is present.
 */
function extractPackOverride(input) {
  if (!input || typeof input !== "string") return null;
  const stripped = input
    .replace(/(?:https?:\/\/)?(?:t\.me|telegram\.me|telegram\.dog)\/(?:addstickers|addemoji)\/[a-zA-Z0-9_]+/gi, "")
    .trim();
  if (!stripped) return null;
  const [name, author] = stripped.split(";");
  const cleanName = (name || "").trim();
  const cleanAuthor = (author || "").trim();
  if (!cleanName && !cleanAuthor) return null;
  return { name: cleanName, author: cleanAuthor };
}

function resolveAuthorAndPack(telegramTitle, override = null) {
  const [forcedPack, forcedAuthor] = String(config.STICKER_DATA || "").split(";");
  const forced = Boolean(config.FORCE_STICKER_DATA);
  const botName = String(config.BOT_INFO || "").split(";")[0] || config.BOT_NAME || "Raganork";
  return {
    packName:
      (override && override.name) ||
      (forced && forcedPack ? forcedPack : telegramTitle) ||
      EXIF_PACK_DEFAULT,
    publisher:
      (override && override.author) ||
      (forced && forcedAuthor ? forcedAuthor : botName) ||
      "Raganork",
  };
}

function sanitizeError(err, token) {
  const msg = String(err?.message || err || "Unknown error");
  return token ? msg.split(token).join("[REDACTED]") : msg;
}

async function fetchTelegramJson(url, token) {
  const res = await fetch(url, { signal: AbortSignal.timeout(FETCH_TIMEOUT_MS) });
  let data;
  try {
    data = await res.json();
  } catch {
    throw new Error(`Telegram API HTTP ${res.status}`);
  }
  if (!data.ok) {
    throw new Error(sanitizeError(data.description || `Telegram API HTTP ${res.status}`, token));
  }
  return data;
}

async function fetchBuffer(url) {
  const res = await fetch(url, { signal: AbortSignal.timeout(FETCH_TIMEOUT_MS) });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return Buffer.from(await res.arrayBuffer());
}

// =================================================================
//                      BAILEYS PACK SENDER
// =================================================================

async function sendBaileysPack(sock, jid, packMeta, stickersData, { tempDir, ephemeralExpiration, quoted } = {}) {
  const baileys = await loadBaileys();
  const {
    jidNormalizedUser,
    MEDIA_PATH_MAP,
    MEDIA_HKDF_KEY_MAPPING,
    sha256,
    encryptedStream,
    generateWAMessageFromContent,
  } = baileys;

  if (!MEDIA_PATH_MAP["sticker-pack"]) {
    MEDIA_PATH_MAP["sticker-pack"] = "/mms/sticker-pack";
    MEDIA_HKDF_KEY_MAPPING["sticker-pack"] = "Sticker Pack";
    MEDIA_PATH_MAP["thumbnail-sticker-pack"] = "/mms/thumbnail-sticker-pack";
    MEDIA_HKDF_KEY_MAPPING["thumbnail-sticker-pack"] = "Sticker Pack Thumbnail";
  }

  const zipEntries = [];
  const protoStickers = [];
  const validStickers = [];
  const seenNames = new Set();

  for (const s of stickersData) {
    const limit = s.isAnimated ? MAX_ANIMATED_HARD_BYTES : MAX_STATIC_BYTES;
    if (!s?.buffer || s.buffer.length > limit) continue;

    const hash = sha256(s.buffer).toString("base64").replace(/\//g, "-");
    let fileName = `${hash}.webp`;
    if (seenNames.has(fileName)) {
      fileName = `${hash}_${validStickers.length}.webp`;
    }
    seenNames.add(fileName);

    zipEntries.push({ name: fileName, data: s.buffer });
    protoStickers.push({
      fileName,
      mimetype: "image/webp",
      isAnimated: Boolean(s.isAnimated),
      emojis: s.emojis || [],
      accessibilityLabel: "sticker",
    });
    validStickers.push({ ...s, fileName });
  }

  if (protoStickers.length === 0) {
    throw new Error("No valid stickers fit within WhatsApp size limits.");
  }

  const first = validStickers[0];
  const thumbBuffer = tempDir
    ? await buildTrayThumbnail(first.buffer, first.isAnimated, tempDir)
    : first.buffer;
  const trayFileName = `${packMeta.id.replace(/[^a-zA-Z0-9._-]/g, "_")}_tray.webp`;
  zipEntries.push({ name: trayFileName, data: thumbBuffer });

  const zipBuffer = createStoreZip(zipEntries);

  let encZip;
  let encThumb;
  try {
    encZip = await encryptedStream(zipBuffer, "sticker-pack");
    const zipUpload = await sock.waUploadToServer(encZip.encFilePath, {
      fileEncSha256B64: encZip.fileEncSha256.toString("base64"),
      mediaType: "sticker-pack",
    });

    encThumb = await encryptedStream(thumbBuffer, "thumbnail-sticker-pack");
    const thumbUpload = await sock.waUploadToServer(encThumb.encFilePath, {
      fileEncSha256B64: encThumb.fileEncSha256.toString("base64"),
      mediaType: "thumbnail-sticker-pack",
    });

    const stickerPackMessage = {
      name: packMeta.name,
      publisher: packMeta.publisher,
      stickerPackId: packMeta.id,
      stickerPackSize: zipBuffer.length,
      stickerPackOrigin: 1,
      stickers: protoStickers,
      trayIconFileName: trayFileName,

      directPath: zipUpload.directPath,
      mediaKey: encZip.mediaKey,
      fileSha256: encZip.fileSha256,
      fileEncSha256: encZip.fileEncSha256,
      fileLength: encZip.fileLength,
      mediaKeyTimestamp: Math.floor(Date.now() / 1000),

      thumbnailDirectPath: thumbUpload.directPath,
      thumbnailSha256: encThumb.fileSha256,
      thumbnailEncSha256: encThumb.fileEncSha256,
      thumbnailHeight: 252,
      thumbnailWidth: 252,
      imageDataHash: sha256(thumbBuffer).toString("base64"),
    };

    const rawUserJid = sock.user?.id || sock.user?.jid || sock.authState?.creds?.me?.id;
    const msg = generateWAMessageFromContent(
      jid,
      { stickerPackMessage },
      {
        userJid: jidNormalizedUser(rawUserJid),
        quoted,
        ephemeralExpiration,
      },
    );

    await sock.relayMessage(jid, msg.message, { messageId: msg.key.id });
    return msg;
  } finally {
    if (encZip?.encFilePath) await fs.unlink(encZip.encFilePath).catch(() => {});
    if (encThumb?.encFilePath) await fs.unlink(encThumb.encFilePath).catch(() => {});
  }
}

// =================================================================
//                      TEMP CLEANUP HELPER
// =================================================================

function cleanOldTempDirs() {
  try {
    const baseDir = getTempSubdir("tgpack");
    for (const entry of fsc.readdirSync(baseDir)) {
      if (entry.startsWith("pack_")) {
        fsc.rmSync(path.join(baseDir, entry), { recursive: true, force: true });
      }
    }
  } catch {}
}

// =================================================================
//                        MAIN COMMAND
// =================================================================

const prefix = helpPrefix();

Module(
  {
    name: "tgpack",
    pattern: "tgpack ?(.*)",
    desc: `Convert Telegram sticker/emoji packs to WhatsApp packs (auto-split > ${MAX_PACK_SIZE}, native JS TGS support). Optional custom pack name: append "packname;author".`,
    use: "utility",
    usage: `${prefix}tgpack https://t.me/addstickers/PackName [packname;author]`,
  },
  async (message, match) => {
    const token = String(config.TELE_TOKEN || process.env.TELE_TOKEN || "").trim();
    if (!token) {
      return await message.sendReply(
        `❌ *TELE_TOKEN* is missing.\nSet it with \`${helpPrefix()}setvar TELE_TOKEN=your_bot_token\` or in your environment.`,
      );
    }

    const rawInput = (match?.[1] || "").trim() || (message.reply_message?.text || "").trim();
    const packName = extractPackName(rawInput);
    if (!packName) {
      return await message.sendReply(
        `❌ Invalid link.\nUsage: \`${helpPrefix()}tgpack https://t.me/addstickers/PackName [packname;author]\``,
      );
    }
    const packOverride = extractPackOverride(rawInput);

    const status = await message.sendReply(`🔍 Fetching Telegram pack: *${packName}*...`);
    const updateStatus = async (text) => {
      try {
        if (status?.key) return await message.edit(text, message.jid, status.key);
      } catch {}
      return await message.sendReply(text);
    };

    const tempBase = getTempSubdir("tgpack");
    const tempDir = path.join(tempBase, `pack_${Date.now()}_${crypto.randomBytes(4).toString("hex")}`);

    try {
      const infoUrl = `https://api.telegram.org/bot${token}/getStickerSet?name=${encodeURIComponent(packName)}`;
      const data = await fetchTelegramJson(infoUrl, token);
      const stickers = data.result?.stickers || [];
      const totalStickers = stickers.length;
      if (totalStickers === 0) throw new Error("Sticker pack is empty.");

      const { packName: resolvedTitle, publisher } = resolveAuthorAndPack(data.result.title, packOverride);
      const splits = calculateSplits(totalStickers);
      await fs.mkdir(tempDir, { recursive: true });

      let successCount = 0;
      let failedCount = 0;

      for (let i = 0; i < splits.length; i++) {
        const { start, count } = splits[i];
        const subset = stickers.slice(start, start + count);
        const partNum = i + 1;

        await updateStatus(
          `📦 Processing *${resolvedTitle}*` +
            (splits.length > 1 ? ` (Part ${partNum}/${splits.length})` : "") +
            ` — ${subset.length} stickers...`,
        );

        const processedBatch = [];

        for (let j = 0; j < subset.length; j += BATCH_SIZE) {
          const chunk = subset.slice(j, j + BATCH_SIZE);
          const results = await Promise.all(
            chunk.map(async (sticker) => {
              try {
                const fileRes = await fetchTelegramJson(
                  `https://api.telegram.org/bot${token}/getFile?file_id=${encodeURIComponent(sticker.file_id)}`,
                  token,
                );
                const filePath = fileRes.result.file_path;
                const fileUrl = `https://api.telegram.org/file/bot${token}/${filePath}`;
                const rawBuffer = await fetchBuffer(fileUrl);

                let finalBuffer;
                let isAnimated = false;
                const lower = filePath.toLowerCase();

                if (lower.endsWith(".tgs")) {
                  finalBuffer = await convertTgsToWebp(rawBuffer, tempDir);
                  isAnimated = true;
                } else if (lower.endsWith(".webm") || lower.endsWith(".mp4")) {
                  finalBuffer = await convertVideoToWebp(rawBuffer, tempDir, lower.endsWith(".mp4") ? "mp4" : "webm");
                  isAnimated = true;
                } else {
                  const ext = path.extname(lower).slice(1) || "webp";
                  finalBuffer = await convertImageToWebp(rawBuffer, tempDir, ext);
                }

                const emoji = sticker.emoji || "✨";
                const exif = {
                  "sticker-pack-id": data.result.name || crypto.randomUUID(),
                  "sticker-pack-name": resolvedTitle,
                  "sticker-pack-publisher": publisher,
                  emojis: [emoji],
                };
                const stickerBuffer = await addExif(finalBuffer, exif);

                return {
                  buffer: stickerBuffer,
                  isAnimated,
                  emojis: [emoji],
                };
              } catch (err) {
                failedCount++;
                console.error(`[tgpack] Sticker conversion error: ${sanitizeError(err, token)}`);
                return null;
              }
            }),
          );
          processedBatch.push(...results.filter(Boolean));
        }

        if (processedBatch.length > 0) {
          const packMeta = {
            name: splits.length > 1 ? `${resolvedTitle} (${partNum}/${splits.length})` : resolvedTitle,
            publisher,
            id: `tg.${packName}.${partNum}.${Date.now()}`,
          };

          try {
            await sendBaileysPack(message.client, message.jid, packMeta, processedBatch, {
              tempDir,
              ephemeralExpiration: message.ephemeral?.expiration,
              quoted: message.data,
            });
            successCount += processedBatch.length;
          } catch (err) {
            console.error(`[tgpack] Failed to send Part ${partNum}:`, err);
            await message.sendReply(`⚠️ Failed to send Part ${partNum}: ${sanitizeError(err, token)}`);
          }
        }
      }

      const failNote = failedCount > 0 ? `\n⚠️ Skipped: ${failedCount}` : "";
      await updateStatus(
        `✅ *Conversion Complete!*\n\n📁 *${resolvedTitle}*\n📊 Converted: ${successCount}/${totalStickers}${failNote}\n📦 Packs sent: ${splits.length}`,
      );
    } catch (err) {
      console.error("[tgpack] Error:", sanitizeError(err, token));
      await updateStatus(`❌ Error: ${sanitizeError(err, token)}`);
    } finally {
      await fs.rm(tempDir, { recursive: true, force: true }).catch(() => {});
    }
  },
);

// =================================================================
//                       CLEANUP ON START
// =================================================================

Module(
  {
    on: "start",
  },
  async () => {
    cleanOldTempDirs();
  },
);

module.exports = {
  LottieRenderer,
  SoftwareCanvas,
  parseTgsBuffer,
  convertTgsToWebp,
  convertImageToWebp,
  convertVideoToWebp,
  createStoreZip,
  calculateSplits,
  extractPackName,
  extractPackOverride,
  resolveAuthorAndPack,
  sendBaileysPack,
};
