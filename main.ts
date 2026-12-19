// Tiny Robot Baker: draws one 1024x1024 picture of a small, flour-dusted kitchen
// robot proudly presenting a hilariously lopsided sourdough loaf.
// Pure TypeScript, no dependencies: signed-distance shapes with analytic
// anti-aliasing, painted back to front, then written as a PNG with node:zlib.

import { deflateSync } from "node:zlib";
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname } from "node:path";

const W = 1024;
const H = 1024;
const buf = new Float32Array(W * H * 3);

type RGB = [number, number, number];
type Sdf = (x: number, y: number) => number;
type Shade = (x: number, y: number, d: number) => RGB;

const hex = (h: string): RGB => {
  const n = parseInt(h.replace("#", ""), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
};
const clamp = (v: number, a = 0, b = 1) => (v < a ? a : v > b ? b : v);
const mix = (a: RGB, b: RGB, t: number): RGB => [
  a[0] + (b[0] - a[0]) * t,
  a[1] + (b[1] - a[1]) * t,
  a[2] + (b[2] - a[2]) * t,
];
const smooth = (e0: number, e1: number, x: number) => {
  const t = clamp((x - e0) / (e1 - e0));
  return t * t * (3 - 2 * t);
};

// deterministic noise
let seed = 1234567;
const rand = () => {
  seed = (seed * 1664525 + 1013904223) >>> 0;
  return seed / 4294967296;
};
const hash = (x: number, y: number) => {
  let h = (x * 374761393 + y * 668265263) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
};
const vnoise = (x: number, y: number) => {
  const xi = Math.floor(x), yi = Math.floor(y);
  const xf = x - xi, yf = y - yi;
  const u = xf * xf * (3 - 2 * xf), v = yf * yf * (3 - 2 * yf);
  const a = hash(xi, yi), b = hash(xi + 1, yi), c = hash(xi, yi + 1), d = hash(xi + 1, yi + 1);
  return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v;
};
const fbm = (x: number, y: number) =>
  vnoise(x, y) * 0.5 + vnoise(x * 2.1, y * 2.1) * 0.3 + vnoise(x * 4.3, y * 4.3) * 0.2;

// ---------- SDF primitives (distance in pixels, negative inside) ----------
const circle = (cx: number, cy: number, r: number): Sdf => (x, y) => Math.hypot(x - cx, y - cy) - r;
const ellipse = (cx: number, cy: number, rx: number, ry: number, rot = 0): Sdf => {
  const c = Math.cos(rot), s = Math.sin(rot);
  return (x, y) => {
    const dx = x - cx, dy = y - cy;
    const px = dx * c + dy * s, py = -dx * s + dy * c;
    const k0 = Math.hypot(px / rx, py / ry);
    const k1 = Math.hypot(px / (rx * rx), py / (ry * ry));
    return k1 === 0 ? -Math.min(rx, ry) : (k0 * (k0 - 1)) / k1;
  };
};
const rbox = (cx: number, cy: number, hw: number, hh: number, r: number, rot = 0): Sdf => {
  const c = Math.cos(rot), s = Math.sin(rot);
  return (x, y) => {
    const dx = x - cx, dy = y - cy;
    const px = Math.abs(dx * c + dy * s) - hw + r;
    const py = Math.abs(-dx * s + dy * c) - hh + r;
    return Math.hypot(Math.max(px, 0), Math.max(py, 0)) + Math.min(Math.max(px, py), 0) - r;
  };
};
const capsule = (ax: number, ay: number, bx: number, by: number, r: number): Sdf => (x, y) => {
  const pax = x - ax, pay = y - ay, bax = bx - ax, bay = by - ay;
  const h = clamp((pax * bax + pay * bay) / (bax * bax + bay * bay));
  return Math.hypot(pax - bax * h, pay - bay * h) - r;
};
const union = (...s: Sdf[]): Sdf => (x, y) => {
  let d = Infinity;
  for (const f of s) d = Math.min(d, f(x, y));
  return d;
};
// quadratic bezier stroke approximated by capsule segments
const curve = (p0: number[], p1: number[], p2: number[], r: number, n = 16): Sdf => {
  const segs: Sdf[] = [];
  let px = p0[0], py = p0[1];
  for (let i = 1; i <= n; i++) {
    const t = i / n, u = 1 - t;
    const x = u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0];
    const y = u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1];
    segs.push(capsule(px, py, x, y, r));
    px = x; py = y;
  }
  return union(...segs);
};
const sunion = (k: number, ...s: Sdf[]): Sdf => (x, y) => {
  let d = s[0](x, y);
  for (let i = 1; i < s.length; i++) {
    const b = s[i](x, y);
    const h = clamp(0.5 + (0.5 * (b - d)) / k);
    d = b + (d - b) * h - k * h * (1 - h);
  }
  return d;
};
const inter = (a: Sdf, b: Sdf): Sdf => (x, y) => Math.max(a(x, y), b(x, y));
const grow = (a: Sdf, r: number): Sdf => (x, y) => a(x, y) - r;

// ---------- painting ----------
type Box = [number, number, number, number];
// view transform: lets a whole group (the robot and its loaf) be drawn in its
// own coordinates and scaled into the frame. screen = world * VS + (VX, VY)
let VS = 1, VX = 0, VY = 0;
const paint = (sdfW: Sdf, shadeW: Shade | RGB, boxW: Box, alpha = 1, soft = 1) => {
  let sdf = sdfW, shade = shadeW, box = boxW;
  if (VS !== 1 || VX !== 0 || VY !== 0) {
    const s = VS, ox = VX, oy = VY;
    sdf = (x, y) => sdfW((x - ox) / s, (y - oy) / s) * s;
    if (!Array.isArray(shadeW)) {
      const f = shadeW as Shade;
      shade = (x, y, d) => f((x - ox) / s, (y - oy) / s, d / s);
    }
    box = [boxW[0] * s + ox, boxW[1] * s + oy, boxW[2] * s + ox, boxW[3] * s + oy];
  }
  const x0 = Math.max(0, Math.floor(box[0])), y0 = Math.max(0, Math.floor(box[1]));
  const x1 = Math.min(W - 1, Math.ceil(box[2])), y1 = Math.min(H - 1, Math.ceil(box[3]));
  const fixed = Array.isArray(shade) ? (shade as RGB) : null;
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const d = sdf(x + 0.5, y + 0.5);
      if (d > soft) continue;
      const cov = clamp(0.5 - d / (2 * soft)) * alpha;
      if (cov <= 0) continue;
      const c = fixed ?? (shade as Shade)(x + 0.5, y + 0.5, d);
      const i = (y * W + x) * 3;
      buf[i] += (c[0] - buf[i]) * cov;
      buf[i + 1] += (c[1] - buf[i + 1]) * cov;
      buf[i + 2] += (c[2] - buf[i + 2]) * cov;
    }
  }
};
// shape with a soft, tinted cartoon outline
const paintOutlined = (sdf: Sdf, shade: Shade | RGB, box: Box, line: RGB, lw = 4) => {
  paint(grow(sdf, lw), line, [box[0] - lw - 2, box[1] - lw - 2, box[2] + lw + 2, box[3] + lw + 2]);
  paint(sdf, shade, box);
};
const shadowBlob = (sdf: Sdf, box: Box, alpha: number, blur: number, col: RGB = hex("#6b3d1f")) =>
  paint(sdf, col, [box[0] - blur, box[1] - blur, box[2] + blur, box[3] + blur], alpha, blur);

// light from upper left
const LX = -0.55, LY = -0.75, LZ = 0.6;
const LN = Math.hypot(LX, LY, LZ);
// sphere-ish shading over an ellipse footprint
const domeShade = (cx: number, cy: number, rx: number, ry: number, base: RGB, dark: RGB, hi: RGB, hiAmt = 0.55): Shade =>
  (x, y) => {
    const nx = (x - cx) / rx, ny = (y - cy) / ry;
    const r2 = Math.min(1, nx * nx + ny * ny);
    const nz = Math.sqrt(1 - r2);
    const lam = clamp((nx * LX + ny * LY + nz * LZ) / LN);
    let c = mix(dark, base, smooth(0.0, 0.75, lam));
    const spec = Math.pow(lam, 18) * hiAmt;
    c = mix(c, hi, spec);
    // warm bounce light from the counter on the lower rim
    const bounce = smooth(0.55, 1.0, ny) * smooth(0.3, 1, r2) * 0.25;
    return mix(c, hex("#ffcf8a"), bounce);
  };

// ===================== SCENE =====================

// ---- background wall: warm gradient with a glow behind the robot ----
{
  const top = hex("#f6d9b8"), bot = hex("#eeb98a"), glow = hex("#fff4dc");
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let c = mix(top, bot, y / H);
      const g = Math.exp(-(((x - 520) / 360) ** 2 + ((y - 470) / 330) ** 2));
      c = mix(c, glow, g * 0.85);
      // faint subway tiles
      const ty = y % 56, row = Math.floor(y / 56), tx = (x + (row % 2) * 56) % 112;
      const line = Math.min(ty, 56 - ty, tx, 112 - tx);
      const tl = (1 - smooth(0, 2.2, line)) * 0.07 * (1 - g * 0.8);
      c = mix(c, hex("#b8865e"), tl);
      const vig = Math.hypot((x - 512) / 760, (y - 500) / 760);
      c = mix(c, hex("#8a4f2a"), smooth(0.45, 1.05, vig) * 0.45);
      const i = (y * W + x) * 3;
      buf[i] = c[0]; buf[i + 1] = c[1]; buf[i + 2] = c[2];
    }
  }
}

// ---- wooden counter ----
const COUNTER_Y = 812;
{
  const wood1 = hex("#c98a52"), wood2 = hex("#a8693a"), edge = hex("#7a4524");
  for (let y = COUNTER_Y; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const t = (y - COUNTER_Y) / (H - COUNTER_Y);
      const grain = fbm(x / 140, y / 9) * 0.6 + Math.sin(x / 37 + fbm(x / 80, y / 30) * 5) * 0.08;
      let c = mix(wood1, wood2, clamp(grain));
      if (y > COUNTER_Y + 70) c = mix(c, edge, smooth(COUNTER_Y + 70, H, y) * 0.75);
      c = mix(c, hex("#ffe2b0"), Math.exp(-(((x - 512) / 330) ** 2)) * (1 - t) * 0.35);
      const vig = Math.abs(x - 512) / 512;
      c = mix(c, hex("#5c3018"), smooth(0.5, 1.1, vig) * 0.45);
      const i = (y * W + x) * 3;
      buf[i] = c[0]; buf[i + 1] = c[1]; buf[i + 2] = c[2];
    }
  }
  // top edge highlight + front lip line
  paint(rbox(512, COUNTER_Y + 2, 600, 3, 2), hex("#e9b07a"), [0, COUNTER_Y - 4, W, COUNTER_Y + 8], 0.9);
  paint(rbox(512, COUNTER_Y + 78, 600, 2, 1), hex("#6e3c1e"), [0, COUNTER_Y + 72, W, COUNTER_Y + 84], 0.6);
}

// ---- giant flour bag behind, left (shows how tiny the robot is) ----
{
  const bag = sunion(18,
    rbox(150, 600, 125, 215, 40, -0.06),
    ellipse(150, 395, 120, 40, -0.06),
  );
  shadowBlob(ellipse(170, COUNTER_Y + 6, 150, 18), [0, COUNTER_Y - 30, 340, COUNTER_Y + 40], 0.35, 14);
  const paper = hex("#f3e6cf"), paperD = hex("#c9b08b");
  paintOutlined(bag, (x, y) => {
    let c = mix(paper, paperD, smooth(60, 270, x) * 0.6 + smooth(500, 812, y) * 0.2);
    c = mix(c, hex("#fffaf0"), Math.exp(-(((x - 95) / 40) ** 2)) * 0.5);
    const fold = Math.sin((y + x * 0.3) / 19) * 0.04 * fbm(x / 30, y / 30);
    return mix(c, paperD, fold + 0.02);
  }, [10, 340, 300, 820], hex("#8f6a45"), 4);
  // crumpled top folds
  for (let k = 0; k < 4; k++) {
    paint(curve([60 + k * 55, 370], [80 + k * 55, 395], [70 + k * 55, 430], 2.5), hex("#b39570"), [40, 360, 300, 440], 0.7);
  }
  // label
  paint(rbox(150, 620, 92, 70, 14, -0.06), hex("#5a8fc8"), [40, 540, 260, 700]);
  paint(rbox(150, 620, 84, 62, 10, -0.06), hex("#6fa4dc"), [40, 540, 260, 700], 0.5);
  // "FLOUR" in chunky letters
  {
    const t = 5, top = 574, bot = 618, mid = 596;
    const segs: Sdf[] = [];
    const S = (a: number, b: number, c: number, d: number) => segs.push(capsule(a, b, c, d, t));
    let x = 78;
    S(x, top, x, bot); S(x, top, x + 22, top); S(x, mid, x + 17, mid); // F
    x += 34; S(x, top, x, bot); S(x, bot, x + 20, bot); // L
    x += 46;
    const oRing = ellipse(x, mid, 14, 22); // built now: x keeps moving
    segs.push((px, py) => Math.abs(oRing(px, py)) - t); // O
    x += 26; segs.push(curve([x, top], [x, bot + 18], [x + 12, bot], t, 10), curve([x + 12, bot], [x + 26, bot + 6], [x + 26, top], t, 10)); // U
    x += 38; S(x, top, x, bot); segs.push(curve([x, top], [x + 30, top + 2], [x, mid + 2], t, 10)); S(x + 6, mid + 2, x + 20, bot); // R
    const word = union(...segs);
    const rotW: Sdf = (px, py) => {
      const a = 0.06, dx = px - 150, dy = py - 596;
      return word(150 + dx * Math.cos(a) - dy * Math.sin(a), 596 + dx * Math.sin(a) + dy * Math.cos(a));
    };
    paint(rotW, hex("#ffffff"), [55, 555, 250, 640]);
  }
  // wheat sprig on label
  paint(curve([150, 678], [148, 660], [152, 636], 2.2), hex("#f6d27a"), [120, 628, 180, 686]);
  for (let k = 0; k < 3; k++) {
    const yy = 644 + k * 11;
    paint(ellipse(142, yy, 8, 4.5, 0.6), hex("#f6d27a"), [128, yy - 9, 158, yy + 9]);
    paint(ellipse(158, yy - 3, 8, 4.5, -0.6), hex("#f6d27a"), [145, yy - 12, 172, yy + 7]);
  }
  // spilled flour pile in front of the bag
  const pile = sunion(25, ellipse(250, COUNTER_Y + 10, 120, 26), ellipse(215, COUNTER_Y - 4, 60, 22), ellipse(300, COUNTER_Y + 14, 70, 16));
  paint(pile, (x, y) => mix(hex("#ffffff"), hex("#e7dccb"), smooth(COUNTER_Y - 25, COUNTER_Y + 30, y)), [120, COUNTER_Y - 30, 380, COUNTER_Y + 40], 0.95, 2);
}

// ---- robot geometry ----
const RX = 520; // robot center x
const outline = hex("#3b2a3a");
const shell = hex("#8fd3d0"), shellD = hex("#3f8f9a"), shellH = hex("#ffffff");

// the robot group is drawn in its own coordinates and shrunk into the frame so
// the loaf can be held high overhead (and the robot looks tinier beside the bag)
VS = 0.78; VX = RX - RX * VS; VY = 815 - 815 * VS;

// ground shadow
shadowBlob(ellipse(RX + 10, COUNTER_Y + 6, 190, 22), [RX - 230, COUNTER_Y - 30, RX + 250, COUNTER_Y + 40], 0.45, 16);

// legs + feet
{
  for (const side of [-1, 1]) {
    const lx = RX + side * 52;
    paintOutlined(capsule(lx, 720, lx, 778, 20), domeShade(lx, 750, 22, 40, hex("#9aa7b5"), hex("#4f5c6e"), shellH), [lx - 30, 690, lx + 30, 800], outline, 4);
    paintOutlined(ellipse(lx + side * 10, 790, 44, 24), domeShade(lx + side * 10, 788, 44, 24, shell, shellD, shellH), [lx - 60, 760, lx + 70, 820], outline, 4);
  }
}

// torso
const torso = rbox(RX, 640, 118, 100, 52);
paintOutlined(torso, domeShade(RX, 630, 130, 115, shell, shellD, shellH), [RX - 130, 530, RX + 130, 750], outline, 5);
// belly oven window (it's a baking robot!) glowing warm
{
  const win = rbox(RX, 672, 62, 40, 16);
  paint(grow(win, 6), hex("#d8e3ea"), [RX - 80, 620, RX + 80, 725]);
  paint(win, (x, y) => mix(hex("#ffb347"), hex("#e0602a"), smooth(640, 712, y)), [RX - 70, 625, RX + 70, 720]);
  paint(rbox(RX - 26, 655, 22, 5, 5, -0.5), hex("#fff2c8"), [RX - 55, 640, RX + 5, 670], 0.7);
}

// ---- head ----
const HX = RX - 6, HY = 410;
const head = rbox(HX, HY, 150, 120, 70, -0.06);
// neck
paintOutlined(rbox(RX, 540, 34, 16, 8), hex("#6b7a8c"), [RX - 45, 520, RX + 45, 560], outline, 4);
// ear bolts
for (const side of [-1, 1]) {
  const ex = HX + side * 156, ey = HY + 8 - side * 8;
  paintOutlined(ellipse(ex, ey, 20, 34, -0.06), domeShade(ex, ey, 20, 34, hex("#f2a35c"), hex("#b8622a"), shellH), [ex - 30, ey - 45, ex + 30, ey + 45], outline, 4);
}
paintOutlined(head, domeShade(HX - 10, HY - 10, 165, 140, shell, shellD, shellH), [HX - 170, HY - 140, HX + 170, HY + 140], outline, 5);

// face screen
const screen = rbox(HX + 4, HY + 12, 112, 80, 46, -0.06);
paint(grow(screen, 7), hex("#d9eef0"), [HX - 130, HY - 80, HX + 130, HY + 105]);
paint(screen, (x, y) => {
  const c = mix(hex("#24324a"), hex("#121a2b"), smooth(HY - 70, HY + 95, y));
  return mix(c, hex("#2f4a6a"), Math.exp(-(((x - HX + 50) / 60) ** 2 + ((y - HY + 40) / 30) ** 2)) * 0.6);
}, [HX - 120, HY - 75, HX + 125, HY + 100]);
// screen glare
paint(ellipse(HX - 62, HY - 40, 28, 11, -0.5), hex("#ffffff"), [HX - 100, HY - 60, HX - 25, HY - 20], 0.18);

// proud happy eyes: glowing "^ ^" arcs, slightly tilted up (chin up!)
{
  const eyeC = hex("#7ff3ff");
  for (const side of [-1, 1]) {
    const ex = HX + 4 + side * 50, ey = HY - 6 - side * 3;
    const arc = curve([ex - 26, ey + 10], [ex, ey - 26], [ex + 26, ey + 10], 7.5);
    paint(grow(arc, 7), eyeC, [ex - 50, ey - 50, ex + 50, ey + 35], 0.25, 6);
    paint(arc, eyeC, [ex - 40, ey - 35, ex + 40, ey + 25]);
  }
  // blush
  for (const side of [-1, 1]) {
    const bx = HX + 4 + side * 78, by = HY + 34;
    paint(ellipse(bx, by, 20, 11), hex("#ff7aa8"), [bx - 30, by - 20, bx + 30, by + 20], 0.75, 3);
  }
  // big open proud grin
  const mouth = inter(ellipse(HX + 4, HY + 30, 40, 36), (x, y) => (HY + 30) - y);
  paint(grow(mouth, 3), eyeC, [HX - 50, HY + 20, HX + 55, HY + 75], 0.35, 5);
  paint(mouth, (x, y) => mix(hex("#7ff3ff"), hex("#33a8c9"), smooth(HY + 30, HY + 66, y)), [HX - 45, HY + 25, HX + 50, HY + 70]);
  paint(ellipse(HX + 4, HY + 56, 18, 8), hex("#ff8fb5"), [HX - 20, HY + 45, HX + 30, HY + 66], 0.9);
}

// ---- chef hat, tilted jauntily ----
{
  const hb = rbox(HX + 18, HY - 128, 88, 26, 12, 0.12);
  const puff = sunion(14,
    circle(HX - 30, HY - 190, 52), circle(HX + 28, HY - 222, 60), circle(HX + 82, HY - 180, 48),
    rbox(HX + 22, HY - 160, 80, 30, 14, 0.12),
  );
  const hatShade = domeShade(HX + 25, HY - 195, 120, 80, hex("#ffffff"), hex("#c9cfd8"), hex("#ffffff"), 0.2);
  paintOutlined(puff, hatShade, [HX - 95, HY - 290, HX + 140, HY - 120], outline, 4);
  paintOutlined(hb, (x, y) => mix(hex("#ffffff"), hex("#d3d8e0"), smooth(HY - 150, HY - 102, y)), [HX - 80, HY - 165, HX + 115, HY - 95], outline, 4);
  // pleats
  for (const k of [-40, 0, 40]) {
    const px = HX + 18 + k;
    paint(capsule(px - 3, HY - 145, px + 2, HY - 112, 2), hex("#c0c7d2"), [px - 10, HY - 152, px + 10, HY - 105], 0.8);
  }
}

// ---- flour dusting on the robot: soft powdery patches + speckles ----
const flourPatch = (cx: number, cy: number, rx: number, ry: number, rot: number, a = 0.85) => {
  const e = ellipse(cx, cy, rx, ry, rot);
  paint((x, y) => e(x, y) + (fbm(x / 9, y / 9) - 0.5) * 18, hex("#fffdf8"), [cx - rx - 20, cy - ry - 20, cx + rx + 20, cy + ry + 20], a, 5);
};
{
  // patches clipped to the shapes they sit on
  const onShape = (shape: Sdf, cx: number, cy: number, rx: number, ry: number, rot: number, a = 0.85) => {
    const e = ellipse(cx, cy, rx, ry, rot);
    paint(inter((x, y) => e(x, y) + (fbm(x / 9, y / 9) - 0.5) * 18, grow(shape, -2)), hex("#fffdf8"), [cx - rx - 20, cy - ry - 20, cx + rx + 20, cy + ry + 20], a, 5);
  };
  onShape(head, HX - 115, HY - 60, 45, 30, -0.6, 0.9);
  onShape(head, HX + 130, HY + 70, 30, 40, 0.4, 0.75);
  onShape(head, HX - 120, HY + 80, 25, 20, 0, 0.6);
  onShape(torso, RX - 95, 590, 40, 30, 0.3, 0.85);
  onShape(torso, RX + 90, 720, 50, 25, 0, 0.7);
  // a flour smudge on the screen cheek (wiped with a mitt)
  paint(inter((x, y) => ellipse(HX + 92, HY + 62, 30, 12, -0.4)(x, y) + (fbm(x / 7, y / 7) - 0.5) * 10, screen), hex("#e9eef5"), [HX + 50, HY + 40, HX + 130, HY + 85], 0.55, 4);
  // speckles over the robot
  seed = 99;
  for (let i = 0; i < 260; i++) {
    const x = RX - 170 + rand() * 340, y = HY - 140 + rand() * 470;
    if (head(x, y) < -3 || torso(x, y) < -3) {
      const r = 1.2 + rand() * 2.6;
      paint(circle(x, y, r), hex("#ffffff"), [x - 5, y - 5, x + 5, y + 5], 0.55 + rand() * 0.4);
    }
  }
}

// ---- arms (behind the loaf) ----
// LOAF_X/LOAF_Y: centre of the loaf's flat bottom
const LOAF_X = RX + 5, LOAF_Y = 112; // held high above its head
{
  const armShade = (cx: number, cy: number) => domeShade(cx, cy, 40, 60, shell, shellD, shellH);
  // both arms stretched straight up, hoisting the loaf like a trophy
  paintOutlined(union(capsule(RX - 118, 590, RX - 205, 420, 20), capsule(RX - 205, 420, RX - 208, 150, 20)), armShade(RX - 180, 380), [RX - 250, 120, RX - 80, 640], outline, 4);
  paintOutlined(union(capsule(RX + 118, 590, RX + 215, 420, 20), capsule(RX + 215, 420, RX + 222, 145, 20)), armShade(RX + 190, 380), [RX + 80, 115, RX + 265, 640], outline, 4);
}

// ---- THE LOAF: hilariously lopsided sourdough ----
{
  const rot = -0.09; // the whole loaf tips over a little
  const c = Math.cos(rot), s = Math.sin(rot);
  const L = (lx: number, ly: number) => [LOAF_X + lx * c - ly * s, LOAF_Y + lx * s + ly * c];
  // a sourdough loaf on a flat bottom whose dome rose wildly to one side:
  // a huge leaning puff on the left, a sad deflated slump on the right
  // a wide boule dome sitting on the base, one side over-risen into a big lobe
  const p1 = L(-10, 0), p2 = L(-150, -128), p3 = L(150, -38);
  const boule = ellipse(p1[0], p1[1], 175, 142, rot);
  const lobe = ellipse(p2[0], p2[1], 108, 124, rot - 0.45); // over-proofed lobe ballooning out
  const loaf = sunion(16,
    boule,
    lobe,
    ellipse(p3[0], p3[1], 92, 62, rot), // sad, squat, deflated end (blunt, not tapered)
  );
  const flat = (x: number, y: number) => (LOAF_Y + (x - LOAF_X) * Math.tan(rot)) - y; // flat bottom
  // smooth intersection tucks the bottom corners under like a real loaf
  const loafS = (x: number, y: number) => {
    const a = loaf(x, y), b = -flat(x, y), k = 22;
    const h = clamp(0.5 - (0.5 * (b - a)) / k);
    return b + (a - b) * h + k * h * (1 - h);
  };
  const bx: Box = [LOAF_X - 300, LOAF_Y - 290, LOAF_X + 260, LOAF_Y + 30];
  // soft shadow of loaf onto robot body
  paint(grow(loafS, 4), hex("#1f3d45"), [bx[0], bx[1] + 10, bx[2] + 15, bx[3] + 25], 0.22, 12);
  const crustL = hex("#f0bd66"), crustM = hex("#d28a3c"), crustD = hex("#8f4c1d"), burnt = hex("#4a2410");
  paintOutlined(loafS, (x, y, d) => {
    const nx = (x - (LOAF_X - 60)) / 240, ny = (y - (LOAF_Y - 110)) / 170;
    const rim = smooth(-30, 0, d); // near the edge -> darker, gives volume
    const lam = clamp(0.62 - nx * 0.5 - ny * 0.8);
    let col = mix(crustD, crustM, smooth(0.0, 0.45, lam));
    col = mix(col, crustL, smooth(0.6, 1.0, lam) * 0.8);
    col = mix(col, crustD, rim * 0.5);
    // gentle blistered crust texture
    col = mix(col, crustD, smooth(0.66, 0.82, fbm(x / 8, y / 8)) * 0.22);
    // over-baked bottom edge on the slumped side
    const bp = L(165, -8);
    const bd = Math.hypot((x - bp[0]) / 75, (y - bp[1]) / 34);
    col = mix(col, burnt, smooth(1.0, 0.3, bd) * 0.6);
    return col;
  }, bx, hex("#4a2210"), 4);
  // the crease where the over-proofed lobe bursts out of the boule
  const crease: Sdf = (x, y) => Math.abs(boule(x, y) - lobe(x, y)) - 3;
  paint(inter(crease, inter(grow(loafS, -5), (x, y) => Math.max(boule(x, y), lobe(x, y)) - 26)), hex("#7a3a16"), bx, 0.8, 2.5);
  // classic diagonal sourdough scores, opened into pale "ears";
  // they bunch up and bend as the loaf leans over
  const scores = [
    [L(-240, -135), L(-205, -215), L(-130, -238)],
    [L(-75, -50), L(-10, -118), L(70, -116)],
    [L(-5, -15), L(30, -60), L(60, -78)],
  ];
  for (const [a, m, b] of scores) {
    const sc = curve(a, m, b, 10);
    paint(inter(grow(sc, 5), grow(loafS, -6)), hex("#9a5320"), bx, 0.95, 2);
    paint(inter(sc, grow(loafS, -8)), (x, y) => mix(hex("#fff3d6"), hex("#f3cf8e"), smooth(0.3, 0.7, fbm(x / 6, y / 6))), bx);
  }
  // flour dusting on top of the loaf
  seed = 7;
  for (let i = 0; i < 240; i++) {
    const x = LOAF_X - 300 + rand() * 550, y = LOAF_Y - 260 + rand() * 260;
    const d = loafS(x, y);
    if (d < -6 && d > -60) {
      paint(circle(x, y, 1.3 + rand() * 2.8), hex("#fffaf0"), [x - 6, y - 6, x + 6, y + 6], 0.5 + rand() * 0.45);
    }
  }
  const dustTop = L(-165, -195);
  paint(inter((x, y) => ellipse(dustTop[0], dustTop[1], 85, 34, rot - 0.3)(x, y) + (fbm(x / 8, y / 8) - 0.5) * 22, grow(loafS, -4)), hex("#fff8ec"), bx, 0.55, 6);

  // a cheeky little wisp of smoke rising from the over-baked end
  const sp = L(195, -45);
  const smoke = curve([sp[0], sp[1] - 10], [sp[0] + 35, sp[1] - 60], [sp[0] + 5, sp[1] - 105], 6);
  const smoke2 = curve([sp[0] + 5, sp[1] - 105], [sp[0] - 25, sp[1] - 140], [sp[0] + 15, sp[1] - 175], 5);
  paint(union(smoke, smoke2), hex("#8c8c96"), [sp[0] - 50, sp[1] - 200, sp[0] + 70, sp[1] + 10], 0.45, 4);

  // a proud blue "1st" prize rosette pinned to the wonky loaf
  const rp = L(95, -62);
  const rx = rp[0], ry = rp[1];
  for (const [ang, len] of [[0.35, 62], [-0.35, 58]] as const) {
    const ex = rx + Math.sin(ang) * len, ey = ry + Math.cos(ang) * len;
    const ribbon = capsule(rx, ry, ex, ey, 13);
    const notch = circle(ex, ey + 10, 12);
    paintOutlined((x, y) => Math.max(ribbon(x, y), -notch(x, y)), hex("#2f6fd0"), [rx - 50, ry - 10, rx + 50, ry + 85], outline, 3);
  }
  const petals: Sdf = (x, y) => {
    const a = Math.atan2(y - ry, x - rx);
    return Math.hypot(x - rx, y - ry) - (36 + Math.sin(a * 12) * 4);
  };
  paintOutlined(petals, hex("#3f86e8"), [rx - 50, ry - 50, rx + 50, ry + 50], outline, 3);
  paint(circle(rx, ry, 25), domeShade(rx, ry, 25, 25, hex("#ffd75e"), hex("#e09a1c"), hex("#ffffff"), 0.4), [rx - 30, ry - 30, rx + 30, ry + 30]);
  // "1st"
  const one = union(capsule(rx - 9, ry - 9, rx - 4, ry - 13, 3.2), capsule(rx - 4, ry - 13, rx - 4, ry + 12, 3.2));
  const sS = curve([rx + 12, ry - 4], [rx + 1, ry - 4], [rx + 4, ry + 1], 2.4, 8);
  const sS2 = curve([rx + 4, ry + 1], [rx + 14, ry + 4], [rx + 3, ry + 9], 2.4, 8);
  const tT = union(capsule(rx + 17, ry - 9, rx + 17, ry + 8, 2.4), capsule(rx + 13, ry - 3, rx + 22, ry - 3, 2.2));
  paint(union(one, sS, sS2, tT), hex("#7a3d0c"), [rx - 20, ry - 20, rx + 30, ry + 20]);
}

// ---- oven mitts gripping the loaf (red gingham) ----
{
  const mitt = (cx: number, cy: number, rot: number, flip: number) => {
    const body = ellipse(cx, cy, 36, 44, rot);
    const thumb = ellipse(cx + flip * 30 * Math.cos(rot), cy - 18 + flip * 30 * Math.sin(rot), 15, 22, rot + flip * 0.7);
    const m = sunion(8, body, thumb);
    const cuff = rbox(cx, cy + 40, 34, 12, 8, rot);
    const sh = domeShade(cx, cy, 44, 50, hex("#e2463f"), hex("#8f1f22"), hex("#ffffff"), 0.3);
    paintOutlined(m, (x, y) => {
      let col = sh(x, y, 0);
      const gx = Math.floor((x + 1000) / 12) % 2, gy = Math.floor((y + 1000) / 12) % 2;
      if (gx === 1 && gy === 1) col = mix(col, hex("#ffffff"), 0.55);
      else if (gx !== gy) col = mix(col, hex("#ffffff"), 0.22);
      return col;
    }, [cx - 70, cy - 70, cx + 70, cy + 60], outline, 4);
    paintOutlined(cuff, hex("#fbeee2"), [cx - 55, cy + 20, cx + 55, cy + 60], outline, 3);
    flourPatch(cx - 8, cy - 18, 14, 9, 0.3, 0.6);
  };
  mitt(RX - 206, 122, 0.3, 1);
  mitt(RX + 222, 116, -0.3, -1);
}

// ---- sparkles of pride around the loaf ----
const sparkle = (cx: number, cy: number, r: number, col: RGB, a = 1) => {
  const star: Sdf = (x, y) => {
    const dx = Math.abs(x - cx), dy = Math.abs(y - cy);
    const d1 = (dx / (r * 0.22) + dy / r) - 1;
    const d2 = (dx / r + dy / (r * 0.22)) - 1;
    return Math.min(d1, d2) * r * 0.2;
  };
  paint(circle(cx, cy, r * 0.6), col, [cx - r, cy - r, cx + r, cy + r], 0.25 * a, r * 0.5);
  paint(star, col, [cx - r - 2, cy - r - 2, cx + r + 2, cy + r + 2], a);
};
sparkle(LOAF_X - 215, LOAF_Y - 170, 26, hex("#fff6c2"));
sparkle(LOAF_X + 200, LOAF_Y - 120, 18, hex("#fff6c2"));
sparkle(LOAF_X - 250, LOAF_Y - 60, 14, hex("#ffffff"), 0.9);
sparkle(HX + 190, HY - 160, 16, hex("#fff6c2"));

// ---- floating flour puffs in the air ----
{
  seed = 4242;
  for (let i = 0; i < 26; i++) {
    const x = 260 + rand() * 560, y = 160 + rand() * 640;
    const r = 3 + rand() * 9;
    paint(circle(x, y, r), hex("#ffffff"), [x - r * 3, y - r * 3, x + r * 3, y + r * 3], 0.25 + rand() * 0.25, r);
  }
  for (let i = 0; i < 6; i++) {
    const x = RX - 175 + i * 14 - rand() * 10, y = 530 - i * 18;
    paint(circle(x, y, 14 - i), hex("#ffffff"), [x - 40, y - 40, x + 40, y + 40], 0.28, 12);
  }
}
VS = 1; VX = 0; VY = 0; // back to screen coordinates

// ---- speech bubble: "TA-DA!" ----
{
  const bx = 838, by = 402;
  const tailTip = [642, 452]; // the robot's head, on screen
  const tail: Sdf = (x, y) =>
    capsule(bx - 120, by + 35, tailTip[0], tailTip[1], 4)(x, y) - clamp(Math.hypot(x - tailTip[0], y - tailTip[1]) / 120) * 26;
  const bubble = sunion(20, ellipse(bx, by, 166, 88, -0.08), tail);
  paint(bubble, hex("#7a4524"), [bx - 230, by - 110, bx + 190, by + 120], 0.18, 14);
  paintOutlined(bubble, (x, y) => mix(hex("#ffffff"), hex("#fff1db"), smooth(by - 90, by + 95, y)), [bx - 215, by - 100, bx + 180, by + 105], outline, 6);

  // chunky hand-drawn letters built from strokes
  const strokes: number[][] = [];
  const S = (x0: number, y0: number, x1: number, y1: number) => strokes.push([x0, y0, x1, y1]);
  const ox = bx - 150, oy = by - 34, hgt = 70;
  // T
  S(ox, oy, ox + 44, oy); S(ox + 22, oy, ox + 22, oy + hgt);
  // A
  let x = ox + 56;
  S(x, oy + hgt, x + 22, oy); S(x + 22, oy, x + 44, oy + hgt); S(x + 10, oy + 44, x + 34, oy + 44);
  // -
  x += 64; S(x, oy + 38, x + 16, oy + 38);
  // D (stem + bowl)
  x += 38; S(x, oy, x, oy + hgt);
  const dBowl = curve([x, oy], [x + 62, oy + hgt / 2], [x, oy + hgt], 7.5, 20);
  // A
  x += 52;
  S(x, oy + hgt, x + 22, oy); S(x + 22, oy, x + 44, oy + hgt); S(x + 10, oy + 44, x + 34, oy + 44);
  // !
  x += 58; S(x, oy, x - 2, oy + 48);
  const dot = circle(x - 2, oy + 66, 7.5);
  const letters = union(dBowl, dot, ...strokes.map(([a, b, c, d]) => capsule(a, b, c, d, 7.5)));
  const tilt = 0.06;
  const ct = Math.cos(tilt), st = Math.sin(tilt);
  const rotL: Sdf = (px, py) => {
    const dx = px - bx, dy = py - by;
    return letters(bx + (dx * ct - dy * st) / 0.86, by + (dx * st + dy * ct) / 0.86) * 0.86; // letters at 86%
  };
  paint(grow(rotL, 5), hex("#5c2a12"), [bx - 175, by - 70, bx + 175, by + 75]);
  paint(rotL, (px, py) => mix(hex("#ffb238"), hex("#e2582b"), smooth(by - 40, by + 40, py)), [bx - 175, by - 70, bx + 175, by + 75]);
}

// ---- subtle film grain, then write PNG ----
const out = Buffer.alloc((W * 3 + 1) * H);
for (let y = 0; y < H; y++) {
  out[y * (W * 3 + 1)] = 0;
  for (let x = 0; x < W; x++) {
    const i = (y * W + x) * 3;
    const g = 0;
    for (let k = 0; k < 3; k++) {
      out[y * (W * 3 + 1) + 1 + x * 3 + k] = Math.round(clamp(buf[i + k] + g) * 255);
    }
  }
}
const crcTable = new Uint32Array(256).map((_, n) => {
  let c = n;
  for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
  return c >>> 0;
});
const crc32 = (b: Buffer) => {
  let c = 0xffffffff;
  for (let i = 0; i < b.length; i++) c = crcTable[(c ^ b[i]) & 255] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
};
const chunk = (type: string, data: Buffer) => {
  const len = Buffer.alloc(4); len.writeUInt32BE(data.length);
  const td = Buffer.concat([Buffer.from(type, "ascii"), data]);
  const crc = Buffer.alloc(4); crc.writeUInt32BE(crc32(td));
  return Buffer.concat([len, td, crc]);
};
const ihdr = Buffer.alloc(13);
ihdr.writeUInt32BE(W, 0); ihdr.writeUInt32BE(H, 4);
ihdr[8] = 8; ihdr[9] = 2; ihdr[10] = 0; ihdr[11] = 0; ihdr[12] = 0;
const png = Buffer.concat([
  Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]),
  chunk("IHDR", ihdr),
  chunk("IDAT", deflateSync(out, { level: 9 })),
  chunk("IEND", Buffer.alloc(0)),
]);
const target = process.argv[2] ?? "/output/entry.png";
mkdirSync(dirname(target), { recursive: true });
writeFileSync(target, png);
console.log(`wrote ${target} (${png.length} bytes)`);
