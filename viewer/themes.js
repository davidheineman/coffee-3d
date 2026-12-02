// Art direction for café cups: town-specific landmarks and plants on the island, a prop scene on the
// saucer, and a little animation. Everything is low-poly in cup units (the island is ~0.86 across).
import * as THREE from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';

const V = (x, y, z) => new THREE.Vector3(x, y, z);
const TAU = Math.PI * 2;

export function seeded(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), a | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const mat = ({ x = 0, y = 0, z = 0, rx = 0, ry = 0, rz = 0, s = 1 } = {}) => new THREE.Matrix4().compose(
  V(x, y, z), new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, ry, rz, 'YXZ')), Array.isArray(s) ? V(...s) : V(s, s, s),
);
// Stand something on a ring at angle `a`: local +x runs along the ring, local +z points at the centre.
const onRing = (a, r, y, s = 1, extra = {}) => mat({ x: Math.cos(a) * r, y, z: Math.sin(a) * r, ry: -a - Math.PI / 2, s, ...extra });
const ringYaw = (a) => -a - Math.PI / 2;
export const saucerY = (r) => (r < 1.5 ? 0.1 + (r - 1) * 0.12 : 0.16 + (r - 1.5) * 0.25);

const G = {
  cyl: (rt, rb, h, seg = 7) => new THREE.CylinderGeometry(rt, rb, h, seg).translate(0, h / 2, 0),
  cone: (r, h, seg = 7) => new THREE.ConeGeometry(r, h, seg).translate(0, h / 2, 0),
  box: (w, h, d) => new THREE.BoxGeometry(w, h, d).translate(0, h / 2, 0),
  blob: (r, detail = 0) => new THREE.IcosahedronGeometry(r, detail),
  sphere: (r, w = 10, h = 7) => new THREE.SphereGeometry(r, w, h),
  torus: (r, t, rs = 5, ts = 18) => new THREE.TorusGeometry(r, t, rs, ts),
  hip: () => new THREE.ConeGeometry(Math.SQRT1_2, 1, 4).rotateY(Math.PI / 4).translate(0, 0.5, 0),
};

/** Collects flat-shaded parts and merges them into one mesh per colour. */
class Kit {
  constructor() { this.parts = new Map(); }
  add(geom, color, m, emissive = false) {
    const g = geom.index ? geom.toNonIndexed() : geom.clone();
    for (const k of Object.keys(g.attributes)) if (k !== 'position' && k !== 'normal') g.deleteAttribute(k);
    g.applyMatrix4(m);
    const key = `${color}|${emissive}`;
    if (!this.parts.has(key)) this.parts.set(key, []);
    this.parts.get(key).push(g);
  }
  build(parent) {
    for (const [key, geoms] of this.parts) {
      const [color, emissive] = key.split('|');
      const glow = emissive === 'true';
      const mesh = new THREE.Mesh(mergeGeometries(geoms), new THREE.MeshStandardMaterial({
        color: +color, roughness: 0.8, flatShading: true, emissive: glow ? +color : 0, emissiveIntensity: glow ? 1.4 : 0,
      }));
      mesh.castShadow = mesh.receiveShadow = !glow;
      parent.add(mesh);
    }
    this.parts.clear();
    return parent;
  }
}

const put = (kit, M, geom, color, local, emissive) => kit.add(geom, color, M.clone().multiply(mat(local)), emissive);
function rod(kit, M, a, b, r, color, seg = 6) {
  const d = b.clone().sub(a);
  const q = new THREE.Quaternion().setFromUnitVectors(V(0, 1, 0), d.clone().normalize());
  kit.add(G.cyl(r, r, d.length(), seg), color, M.clone().multiply(new THREE.Matrix4().compose(a, q, V(1, 1, 1))));
}

/** Random points in an annulus (and optional arc), keeping `gap` from each other and from `taken`. */
function scatter(rand, n, rMin, rMax, gap, taken = [], arc = [0, TAU]) {
  const out = [];
  for (let tries = 0; out.length < n && tries < n * 80; tries++) {
    const a = arc[0] + rand() * (arc[1] - arc[0]);
    const r = Math.sqrt(rMin * rMin + rand() * (rMax * rMax - rMin * rMin));
    const p = { a, r, x: Math.cos(a) * r, z: Math.sin(a) * r };
    if (taken.concat(out).every((q) => Math.hypot(q.x - p.x, q.z - p.z) > gap)) out.push(p);
  }
  taken.push(...out);
  return out;
}

// ---------------------------------------------------------------- models (unit sized, base at y=0)

function redwood(kit, M, rand) { // 1 tall
  put(kit, M, G.cyl(0.014, 0.055, 0.55), 0x8b4a2b);
  for (let i = 0; i < 6; i++) {
    const t = i / 6;
    put(kit, M, G.cone(0.17 * (1 - t * 0.7), 0.3), i % 2 ? 0x2c4a2b : 0x3a5f37, { y: 0.16 + t * 0.6, ry: rand() * TAU });
  }
}

function oak(kit, M, rand) { // ~0.2 tall
  put(kit, M, G.cyl(0.012, 0.02, 0.1), 0x6b4a32);
  for (let i = 0; i < 4; i++) {
    const a = rand() * TAU, d = 0.035 * rand();
    put(kit, M, G.blob(0.055 + 0.025 * rand()), i % 2 ? 0x5b7334 : 0x6f8a42,
      { x: Math.cos(a) * d, y: 0.13 + rand() * 0.03, z: Math.sin(a) * d, s: [1, 0.75, 1] });
  }
}

function palm(kit, M, rand) { // 1 tall
  const lean = 0.08 + rand() * 0.08, a = rand() * TAU;
  const pts = Array.from({ length: 6 }, (_, i) => { const t = i / 5; return V(Math.cos(a) * lean * t * t, t, Math.sin(a) * lean * t * t); });
  for (let i = 0; i < 5; i++) rod(kit, M, pts[i], pts[i + 1], 0.024 - i * 0.002, 0x9a7a55);
  for (let i = 0; i < 11; i++) {
    const frond = new THREE.ConeGeometry(0.05, 0.36, 4).rotateX(Math.PI / 2).scale(1, 0.15, 1).translate(0, 0, 0.18);
    put(kit, M, frond, i % 2 ? 0x4e7a30 : 0x63903c, { ...pts[5], ry: (i / 11) * TAU + rand() * 0.3, rx: 0.25 + rand() * 0.45 });
  }
}

function cypress(kit, M, rand) { // wind-swept Monterey cypress, ~0.4 tall
  rod(kit, M, V(0, 0, 0), V(0.07, 0.28, 0), 0.018, 0x5e4630);
  for (let i = 0; i < 4; i++) {
    put(kit, M, G.blob(0.08 + rand() * 0.03), i % 2 ? 0x2e4a34 : 0x375a3c,
      { x: i * 0.07 - 0.02, y: 0.3 + rand() * 0.06, z: (rand() - 0.5) * 0.06, s: [1.3, 0.45, 1] });
  }
}

function fern(kit, M, rand) {
  for (let i = 0; i < 7; i++) {
    put(kit, M, new THREE.BoxGeometry(0.014, 0.003, 0.07).translate(0, 0, 0.035), 0x4f8a3a, { ry: (i / 7) * TAU + rand() * 0.4, rx: -0.6 });
  }
}

function pumpkin(kit, M) {
  put(kit, M, G.sphere(0.05, 12, 7), 0xe27a1f, { y: 0.032, s: [1, 0.65, 1] });
  put(kit, M, G.cyl(0.005, 0.008, 0.025, 5), 0x5b6a2a, { y: 0.058, rz: 0.2 });
}

function lighthouse(kit, M) { // ~0.45 tall, with a keeper's cottage
  put(kit, M, G.cyl(0.032, 0.048, 0.36, 12), 0xf4f1ea);
  put(kit, M, G.cyl(0.05, 0.05, 0.012, 12), 0x2b2b2b, { y: 0.36 });
  put(kit, M, G.cyl(0.026, 0.026, 0.04, 12), 0xffe2a0, { y: 0.372 }, true);
  put(kit, M, G.cone(0.036, 0.04, 12), 0x9b2c22, { y: 0.412 });
  put(kit, M, G.box(0.12, 0.06, 0.08), 0xf4f1ea, { x: 0.1 });
  put(kit, M, G.hip(), 0x9b2c22, { x: 0.1, y: 0.06, s: [0.13, 0.04, 0.09] });
}

function victorian(kit, M, color) { // painted lady facing local -z, ~0.24 tall
  put(kit, M, G.box(0.08, 0.15, 0.11), color);
  put(kit, M, G.box(0.088, 0.012, 0.118), 0xf7f3ea, { y: 0.145 });
  put(kit, M, G.hip(), 0x4a4f5a, { y: 0.157, s: [0.086, 0.08, 0.116] });
  put(kit, M, G.box(0.042, 0.11, 0.024), 0xf7f3ea, { x: -0.012, y: 0.012, z: -0.062 });
  for (const y of [0.035, 0.085]) put(kit, M, G.box(0.026, 0.03, 0.004), 0x34404e, { x: -0.012, y, z: -0.075 });
  put(kit, M, G.box(0.02, 0.045, 0.004), 0x6b3f2a, { x: 0.025, z: -0.057 });
  put(kit, M, G.box(0.018, 0.028, 0.004), 0x34404e, { x: 0.025, y: 0.09, z: -0.057 });
}

function sutro(kit, M) { // 1 tall, red and white
  const legs = [0, 1, 2].map((i) => {
    const a = (i * TAU) / 3;
    return [V(Math.cos(a) * 0.1, 0, Math.sin(a) * 0.1), V(Math.cos(a) * 0.025, 0.78, Math.sin(a) * 0.025)];
  });
  for (const [a, b] of legs) {
    for (let k = 0; k < 6; k++) rod(kit, M, a.clone().lerp(b, k / 6), a.clone().lerp(b, (k + 1) / 6), 0.009, k % 2 ? 0xf2efe8 : 0xc0392b, 5);
    const tip = V(b.x * 4.5, 1.0, b.z * 4.5);
    rod(kit, M, b, tip, 0.007, 0xc0392b, 5);
    put(kit, M, G.sphere(0.012, 6, 4), 0xff4a3a, { ...tip }, true);
  }
  for (const t of [0.35, 0.7, 1]) {
    const p = legs.map(([a, b]) => a.clone().lerp(b, t));
    for (let i = 0; i < 3; i++) rod(kit, M, p[i], p[(i + 1) % 3], 0.006, 0xf2efe8, 4);
  }
  const arms = legs.map(([, b]) => V(b.x * 3.2, 0.9, b.z * 3.2));
  for (let i = 0; i < 3; i++) rod(kit, M, arms[i], arms[(i + 1) % 3], 0.006, 0xc0392b, 4);
}

function horse(kit, M, coat, dark, grazing = false) { // faces +x, ~0.22 long
  put(kit, M, G.box(0.15, 0.065, 0.055), coat, { y: 0.085 });
  for (const [x, z] of [[-0.055, -0.018], [-0.055, 0.018], [0.055, -0.018], [0.055, 0.018]]) put(kit, M, G.cyl(0.008, 0.007, 0.09, 5), dark, { x, z });
  const headAt = grazing ? V(0.12, 0.03, 0) : V(0.1, 0.21, 0);
  rod(kit, M, V(0.06, 0.13, 0), headAt, 0.02, coat);
  rod(kit, M, V(0.055, 0.15, 0), headAt.clone().add(V(-0.005, 0.012, 0)), 0.008, dark);
  put(kit, M, G.box(0.06, 0.028, 0.028), coat, { ...headAt, x: headAt.x + 0.01, y: headAt.y - 0.014, rz: grazing ? -1.3 : -0.6 });
  rod(kit, M, V(-0.075, 0.14, 0), V(-0.1, 0.06, 0), 0.008, dark);
}

function bike(kit, M, color) { // along +x, ~0.21 long, 0.14 tall
  for (const x of [-0.065, 0.065]) put(kit, M, G.torus(0.04, 0.005), 0x2b2b2b, { x, y: 0.045 });
  const rear = V(-0.065, 0.045, 0), front = V(0.065, 0.045, 0), bb = V(-0.005, 0.045, 0);
  const seat = V(-0.03, 0.11, 0), head = V(0.05, 0.11, 0);
  for (const [a, b] of [[rear, seat], [rear, bb], [bb, seat], [bb, head], [seat, head], [head, front]]) rod(kit, M, a, b, 0.0045, color, 5);
  rod(kit, M, head, V(0.052, 0.13, 0), 0.004, 0x2b2b2b, 5);
  rod(kit, M, V(0.052, 0.13, -0.022), V(0.052, 0.13, 0.022), 0.004, 0x2b2b2b, 5);
  put(kit, M, G.box(0.032, 0.008, 0.012), 0x2b2b2b, { x: -0.032, y: 0.11 });
}

function rider(kit, M, jersey) {
  const hip = V(-0.03, 0.12, 0), shoulder = V(0.025, 0.17, 0);
  rod(kit, M, hip, shoulder, 0.016, jersey);
  put(kit, M, G.sphere(0.016, 7, 5), 0xe0b48a, { x: 0.042, y: 0.19 });
  put(kit, M, G.sphere(0.018, 7, 4), jersey, { x: 0.04, y: 0.198, s: [1.1, 0.7, 1] });
  for (const z of [-0.012, 0.012]) {
    rod(kit, M, V(shoulder.x, shoulder.y, z), V(0.052, 0.13, z * 1.6), 0.005, jersey, 5);
    rod(kit, M, V(hip.x, hip.y, z), V(0.0, 0.07, z), 0.007, 0x2b2b2b, 5);
    rod(kit, M, V(0.0, 0.07, z), V(-0.005, 0.045, z), 0.006, 0x2b2b2b, 5);
  }
}

function railcar(kit, M, loco) { // along +x, 0.26 long
  for (const x of [-0.08, 0.08]) put(kit, M, G.box(0.05, 0.014, 0.06), 0x2b2b2b, { x });
  put(kit, M, G.box(0.24, 0.09, 0.075), 0xd9dcdf, { y: 0.012 });
  put(kit, M, G.box(0.242, 0.02, 0.077), 0x2c3e50, { y: 0.07 });
  put(kit, M, G.box(0.242, 0.012, 0.077), 0xc0392b, { y: 0.035 });
  if (loco) {
    put(kit, M, G.box(0.03, 0.07, 0.075), 0xc0392b, { x: 0.13, y: 0.012 });
    put(kit, M, G.sphere(0.008, 6, 4), 0xfff3c4, { x: 0.146, y: 0.04 }, true);
  }
}

function van(kit, M) { // Hedge's mobile coffee bar, faces +x, service window on local -z
  put(kit, M, G.box(0.24, 0.11, 0.11), 0xefe9dc, { y: 0.025 });
  put(kit, M, G.box(0.242, 0.03, 0.112), 0x2f4a3a, { y: 0.025 });
  put(kit, M, G.box(0.22, 0.012, 0.1), 0xefe9dc, { y: 0.135 });
  put(kit, M, G.box(0.02, 0.045, 0.1), 0x34404e, { x: 0.112, y: 0.085 });
  put(kit, M, G.box(0.1, 0.04, 0.004), 0x3a2a20, { x: -0.02, y: 0.075, z: -0.056 });
  put(kit, M, G.box(0.12, 0.004, 0.045), 0x2f4a3a, { x: -0.02, y: 0.115, z: -0.072, rx: 0.35 });
  for (const x of [-0.075, 0.075]) for (const z of [-0.055, 0.055]) {
    put(kit, M, new THREE.CylinderGeometry(0.025, 0.025, 0.016, 10).rotateX(Math.PI / 2), 0x222222, { x, y: 0.025, z });
  }
  for (const z of [-0.035, 0.035]) put(kit, M, G.sphere(0.008, 6, 4), 0xfff3c4, { x: 0.121, y: 0.045, z }, true);
}

function strawberry(kit, M) {
  put(kit, M, new THREE.ConeGeometry(0.035, 0.07, 8).rotateZ(Math.PI / 2), 0xd42a2a, { y: 0.033 });
  put(kit, M, new THREE.ConeGeometry(0.03, 0.014, 6).rotateZ(-Math.PI / 2), 0x3f7a2e, { x: 0.04, y: 0.033 });
}

function raspberry(kit, M, rand) {
  for (let i = 0; i < 8; i++) {
    const a = rand() * TAU, e = rand() * 1.2;
    put(kit, M, G.sphere(0.011, 6, 4), 0xb3163d, { x: Math.cos(a) * Math.cos(e) * 0.016, y: 0.02 + Math.sin(e) * 0.016, z: Math.sin(a) * Math.cos(e) * 0.016 });
  }
}

function apricotTree(kit, M, rand) {
  put(kit, M, G.cyl(0.006, 0.01, 0.05, 5), 0x6b4a32);
  put(kit, M, G.blob(0.045), rand() < 0.5 ? 0x7d9c46 : 0x6e9040, { y: 0.08, s: [1, 0.8, 1] });
  for (let i = 0; i < 3; i++) {
    const a = rand() * TAU;
    put(kit, M, G.sphere(0.009, 5, 4), 0xf39a3d, { x: Math.cos(a) * 0.04, y: 0.07 + rand() * 0.03, z: Math.sin(a) * 0.04 });
  }
}

function hayBale(kit, M) {
  put(kit, M, new THREE.CylinderGeometry(0.04, 0.04, 0.05, 10).rotateX(Math.PI / 2), 0xd9b45a, { y: 0.04 });
}

function fenceRing(kit, r, n, gapAt = null) {
  const pts = Array.from({ length: n }, (_, i) => (i / n) * TAU);
  pts.forEach((a, i) => {
    const b = pts[(i + 1) % n] + (i === n - 1 ? TAU : 0);
    put(kit, new THREE.Matrix4(), G.box(0.01, 0.05, 0.01), 0xf2efe8, { x: Math.cos(a) * r, z: Math.sin(a) * r });
    if (gapAt !== null && Math.abs(((a - gapAt + Math.PI) % TAU) - Math.PI) < 0.2) return;
    for (const h of [0.022, 0.042]) {
      rod(kit, new THREE.Matrix4(), V(Math.cos(a) * r, h, Math.sin(a) * r), V(Math.cos(b) * r, h, Math.sin(b) * r), 0.003, 0xf2efe8, 4);
    }
  });
}

// ---------------------------------------------------------------- animated bits

function gull() {
  const white = new THREE.MeshStandardMaterial({ color: 0xf7f7f2, flatShading: true });
  const grey = new THREE.MeshStandardMaterial({ color: 0x9aa3a8, flatShading: true });
  const g = new THREE.Group();
  g.add(new THREE.Mesh(new THREE.SphereGeometry(0.018, 6, 4).scale(2.2, 0.8, 0.8), white));
  g.wings = [-1, 1].map((side) => {
    const pivot = new THREE.Group();
    pivot.add(new THREE.Mesh(new THREE.BoxGeometry(0.035, 0.004, 0.09).translate(0, 0, 0.045 * side), grey));
    pivot.side = side;
    g.add(pivot);
    return pivot;
  });
  return g;
}

function fogBank(root, puffTex, rand, { n = 22, y0 = 1.7, r0 = 0.5, r1 = 1.6 } = {}) {
  const puffs = [];
  for (let i = 0; i < n; i++) {
    const p = new THREE.Sprite(new THREE.SpriteMaterial({ map: puffTex, color: 0xffffff, transparent: true, depthWrite: false, opacity: 0.5 }));
    p.userData = { a: rand() * TAU, r: r0 + rand() * (r1 - r0), y: y0 + rand() * 0.35, s: 0.7 + rand() * 0.7, speed: 0.05 + rand() * 0.08 };
    root.add(p);
    puffs.push(p);
  }
  return (t) => {
    for (const p of puffs) {
      const u = p.userData, a = u.a + t * u.speed;
      p.position.set(Math.cos(a) * u.r, u.y + Math.sin(t * 0.5 + u.a) * 0.04, Math.sin(a) * u.r);
      p.scale.setScalar(u.s * (1 + 0.1 * Math.sin(t * 0.7 + u.a)));
      p.material.opacity = 0.6 + 0.15 * Math.sin(t * 0.4 + u.a * 3);
    }
  };
}

// ---------------------------------------------------------------- themes

const SOIL = ['#7fa650', '#8a5d3b', '#77502f', '#664328', '#56381f'];

export const THEMES = {
  // Half Moon Bay: the coffee is the Pacific, the island has sandstone bluffs, a lighthouse and pumpkins.
  coast: {
    color: 0x2e7d8c, liquid: 'ocean', skirt: ['#97ad5b', '#e3c897', '#cfa46b', '#e8d5ae', '#b98654', '#dcb57f'],
    decorate({ island, saucer, cup, root, islandR, clearR, coffeeY, coffeeR, rand }) {
      const kit = new Kit(), taken = [];
      const lh = scatter(rand, 1, islandR * 0.8, islandR * 0.84, 0, taken)[0];
      const lhM = onRing(lh.a, lh.r, 0, 1.15);
      lighthouse(kit, lhM);
      taken.push({ x: lh.x + Math.cos(lh.a + 1.4) * 0.1, z: lh.z + Math.sin(lh.a + 1.4) * 0.1 });
      for (const p of scatter(rand, 6, Math.max(clearR, islandR * 0.5), islandR * 0.9, 0.16, taken)) cypress(kit, onRing(p.a, p.r, 0, 0.8 + rand() * 0.4), rand);
      for (const p of scatter(rand, 7, clearR, islandR * 0.88, 0.07, taken)) pumpkin(kit, onRing(p.a, p.r, 0, 0.5 + rand() * 0.4));
      kit.build(island);

      const rocks = new Kit();
      for (let i = 0; i < 9; i++) {
        const a = rand() * TAU, r = (islandR + coffeeR) / 2 + (rand() - 0.5) * 0.05;
        rocks.add(G.blob(0.03 + rand() * 0.015), rand() < 0.5 ? 0xa88b67 : 0x8f775a,
          mat({ x: Math.cos(a) * r, y: coffeeY + 0.01, z: Math.sin(a) * r, s: [1, 1.4 + rand(), 1], ry: rand() * TAU }));
      }
      rocks.build(cup);

      const patch = new Kit();
      for (const p of scatter(rand, 9, 1.15, 1.5, 0.2, [], [Math.PI - 1.1, Math.PI + 1.1])) {
        pumpkin(patch, onRing(p.a, p.r, saucerY(p.r), 2.2 + rand() * 1.4, { ry: rand() * TAU }));
      }
      for (let i = 0; i < 6; i++) {
        const a = Math.PI + (rand() - 0.5) * 1.6, r = 1.15 + rand() * 0.35;
        patch.add(new THREE.TorusGeometry(0.03, 0.004, 4, 10, 4), 0x4f7a2e, mat({ x: Math.cos(a) * r, y: saucerY(r) + 0.005, z: Math.sin(a) * r, rx: -Math.PI / 2, rz: rand() * TAU }));
      }
      patch.build(saucer);

      const beam = new THREE.Group();
      beam.applyMatrix4(lhM);
      const cone = new THREE.Mesh(
        new THREE.ConeGeometry(0.07, 0.7, 16, 1, true).translate(0, -0.35, 0).rotateZ(Math.PI / 2),
        new THREE.MeshBasicMaterial({ color: 0xfff1b8, transparent: true, opacity: 0.1, depthWrite: false, side: THREE.DoubleSide, blending: THREE.AdditiveBlending }),
      );
      cone.position.y = 0.39;
      beam.add(cone);
      island.add(beam);

      const gulls = [0, 1, 2].map(() => { const g = gull(); root.add(g); return g; });
      return (t) => {
        cone.rotation.y = t * 1.3;
        gulls.forEach((g, i) => {
          const a = t * (0.35 + i * 0.07) + i * 2.1, r = 0.7 + i * 0.25;
          g.position.set(Math.cos(a) * r, 2.15 + i * 0.18 + Math.sin(t * 0.9 + i) * 0.06, Math.sin(a) * r);
          g.rotation.set(0, ringYaw(a), 0.25);
          for (const w of g.wings) w.rotation.x = w.side * (0.15 + Math.sin(t * 7 + i * 2) * 0.45);
        });
      };
    },
  },

  // Redwood City: a grove of coast redwoods towering out of the cup.
  redwoods: {
    color: 0x8b3a2b, skirt: ['#5f8a40', '#7a4a2c', '#6a3f25', '#5a341e', '#4a2b18'],
    decorate({ island, saucer, islandR, clearR, rand }) {
      const kit = new Kit(), taken = [];
      for (const p of scatter(rand, 11, Math.max(clearR + 0.04, islandR * 0.5), islandR * 0.93, 0.17, taken)) {
        redwood(kit, onRing(p.a, p.r, 0, 0.55 + rand() * 0.65), rand);
      }
      for (const p of scatter(rand, 16, clearR, islandR * 0.95, 0.06, taken)) fern(kit, onRing(p.a, p.r, 0, 0.8 + rand() * 0.6), rand);
      kit.build(island);

      const s = new Kit();
      const a = Math.PI + 0.1, r = 1.32, y = saucerY(r);
      const logM = onRing(a, r, y, 1.5, { ry: ringYaw(a) + 0.15 });
      put(s, logM, new THREE.CylinderGeometry(0.05, 0.056, 0.4, 9).rotateZ(Math.PI / 2), 0x7a3f24, { y: 0.052 });
      for (const x of [-0.201, 0.201]) put(s, logM, new THREE.CylinderGeometry(0.048, 0.048, 0.004, 9).rotateZ(Math.PI / 2), 0xd9a77a, { x, y: 0.052 });
      put(s, logM, G.box(0.05, 0.008, 0.06), 0x4f8a3a, { x: 0.05, y: 0.1, ry: 0.4 });
      for (const p of scatter(rand, 5, 1.12, 1.55, 0.1, [{ x: Math.cos(a) * r, z: Math.sin(a) * r }], [Math.PI - 1.1, Math.PI + 1.1])) {
        const M = onRing(p.a, p.r, saucerY(p.r), 1.6 + rand() * 0.8);
        put(s, M, G.cyl(0.007, 0.009, 0.035, 6), 0xf3ead8);
        put(s, M, new THREE.SphereGeometry(0.022, 8, 4, 0, TAU, 0, Math.PI / 2), 0xc8332b, { y: 0.03 });
      }
      for (const p of scatter(rand, 6, 1.1, 1.55, 0.05, [], [Math.PI - 1.2, Math.PI + 1.2])) {
        s.add(G.blob(0.024), 0x6b4426, mat({ x: p.x, y: saucerY(p.r) + 0.018, z: p.z, s: [1, 1.3, 1], rz: 1.2 }));
      }
      redwood(s, onRing(Math.PI - 0.8, 1.3, saucerY(1.3), 0.45), rand);
      s.build(saucer);
    },
  },

  // Palo Alto: palms and El Palo Alto, the town's twin-trunked redwood; bikes on the saucer.
  paloalto: {
    color: 0x8c1515, skirt: SOIL,
    decorate({ island, saucer, islandR, clearR, rand }) {
      const kit = new Kit(), taken = [];
      const big = scatter(rand, 1, Math.max(clearR + 0.06, islandR * 0.6), islandR * 0.8, 0, taken)[0];
      redwood(kit, onRing(big.a, big.r, 0, 1.2), rand);
      redwood(kit, onRing(big.a + 0.12, big.r, 0, 0.95), rand);
      taken.push({ x: Math.cos(big.a + 0.12) * big.r, z: Math.sin(big.a + 0.12) * big.r });
      for (const p of scatter(rand, 8, Math.max(clearR, islandR * 0.45), islandR * 0.93, 0.15, taken)) palm(kit, onRing(p.a, p.r, 0, 0.38 + rand() * 0.22), rand);
      kit.build(island);

      const s = new Kit();
      const a = Math.PI, colors = [0x8c1515, 0x2f5d50, 0xe2b23a];
      for (let i = 0; i < 3; i++) {
        const r = 1.16 + i * 0.17;
        const M = onRing(a, r, saucerY(r), 2, { ry: ringYaw(a) + Math.PI / 2 });
        bike(s, M, colors[i]);
        rod(s, M, V(-0.02, 0, -0.035), V(-0.02, 0.07, -0.035), 0.005, 0x9aa0a6, 5);
        rod(s, M, V(-0.02, 0, 0.035), V(-0.02, 0.07, 0.035), 0.005, 0x9aa0a6, 5);
        rod(s, M, V(-0.02, 0.07, -0.035), V(-0.02, 0.07, 0.035), 0.005, 0x9aa0a6, 5);
      }
      s.build(saucer);
    },
  },

  // Sand Hill Road: golden hills and oaks, with a loop of cyclists; a road bike on the saucer.
  sandhill: {
    color: 0xd9a933, skirt: ['#c9a94e', '#a87b46', '#8f6538', '#7a532c', '#66431f'],
    decorate({ island, saucer, islandR, clearR, rand }) {
      const kit = new Kit(), taken = [];
      for (const p of scatter(rand, 3, islandR * 0.6, islandR * 0.72, 0.4, taken)) {
        kit.add(G.sphere(1, 14, 7), 0xd8b55a, onRing(p.a, p.r, -0.01, 1, { s: [0.24, 0.08, 0.16] }).multiply(new THREE.Matrix4()));
        oak(kit, onRing(p.a, p.r, 0.055, 1.1), rand);
      }
      for (const p of scatter(rand, 8, Math.max(clearR, islandR * 0.4), islandR * 0.82, 0.12, taken)) oak(kit, onRing(p.a, p.r, 0, 0.9 + rand() * 0.5), rand);
      kit.build(island);

      const road = new THREE.Mesh(
        new THREE.RingGeometry(islandR * 0.88, islandR * 0.97, 96).rotateX(-Math.PI / 2),
        new THREE.MeshStandardMaterial({ color: 0x6f6b66, roughness: 0.9 }),
      );
      road.position.y = 0.004;
      road.receiveShadow = true;
      island.add(road);
      const dashes = new Kit();
      for (let i = 0; i < 40; i++) {
        const a = (i / 40) * TAU;
        dashes.add(G.box(0.025, 0.002, 0.005), 0xf2e6b8, onRing(a, islandR * 0.925, 0.004));
      }
      dashes.build(island);

      const riders = [0xc0392b, 0x2f7dc0, 0xe2b23a, 0x2f5d50].map((jersey) => {
        const g = new THREE.Group();
        const k = new Kit();
        bike(k, new THREE.Matrix4(), 0x2b2b2b);
        rider(k, new THREE.Matrix4(), jersey);
        k.build(g);
        g.scale.setScalar(0.6);
        island.add(g);
        return g;
      });

      const s = new Kit();
      bike(s, onRing(Math.PI, 1.26, saucerY(1.26), 2.8, { rx: 0.3 }), 0xd9a933);
      put(s, onRing(Math.PI + 0.5, 1.3, saucerY(1.3), 1.6), G.cyl(0.022, 0.022, 0.08, 10), 0x2f7dc0);
      put(s, onRing(Math.PI + 0.5, 1.3, saucerY(1.3), 1.6), G.cyl(0.01, 0.014, 0.02, 8), 0x2b2b2b, { y: 0.08 });
      s.build(saucer);

      return (t) => riders.forEach((g, i) => {
        const a = -t * 0.35 + i * 1.3 + Math.sin(t * 0.3 + i) * 0.08;
        g.position.set(Math.cos(a) * islandR * (0.905 + (i % 2) * 0.04), 0.004, Math.sin(a) * islandR * (0.905 + (i % 2) * 0.04));
        g.rotation.y = ringYaw(a) + Math.PI;
      });
    },
  },

  // Woodside: horse country under redwoods and oaks, fenced paddock, hay on the saucer.
  woodside: {
    color: 0x2f5d3a, skirt: SOIL,
    decorate({ island, saucer, islandR, clearR, rand }) {
      const kit = new Kit(), taken = [];
      for (const p of scatter(rand, 4, Math.max(clearR + 0.04, islandR * 0.55), islandR * 0.88, 0.2, taken)) redwood(kit, onRing(p.a, p.r, 0, 0.6 + rand() * 0.35), rand);
      for (const p of scatter(rand, 7, Math.max(clearR, islandR * 0.4), islandR * 0.88, 0.12, taken)) oak(kit, onRing(p.a, p.r, 0, 0.9 + rand() * 0.5), rand);
      fenceRing(kit, islandR * 0.96, 36, rand() * TAU);
      kit.build(island);

      const s = new Kit();
      horse(s, onRing(Math.PI - 0.4, 1.3, saucerY(1.3), 2, { ry: ringYaw(Math.PI - 0.4) + 0.4 }), 0x7b4a2a, 0x3a2a20);
      horse(s, onRing(Math.PI + 0.4, 1.35, saucerY(1.35), 1.9, { ry: ringYaw(Math.PI + 0.4) + 2.6 }), 0xe9e3d6, 0x6b6158, true);
      for (const [a, r] of [[Math.PI + 1.15, 1.22], [Math.PI + 1.35, 1.42], [Math.PI + 1.0, 1.42]]) hayBale(s, onRing(a, r, saucerY(r), 1.8, { ry: rand() }));
      s.build(saucer);
    },
  },

  // Los Altos: the orchard town (apricots), café string lights, and a heap of berries on the saucer.
  orchard: {
    color: 0xb0233c, skirt: SOIL,
    decorate({ island, saucer, islandR, clearR, rand }) {
      const kit = new Kit();
      const step = 0.12;
      for (let x = -islandR; x <= islandR; x += step) {
        for (let z = -islandR; z <= islandR; z += step) {
          const r = Math.hypot(x, z);
          if (r < clearR + 0.04 || r > islandR * 0.9 || rand() < 0.3) continue;
          apricotTree(kit, mat({ x, z, ry: rand() * TAU, s: 1.1 + rand() * 0.4 }), rand);
        }
      }
      const a0 = rand() * TAU;
      const poles = [0, 1, 2, 3].map((i) => {
        const a = a0 + (i * TAU) / 4, r = islandR * 0.93;
        rod(kit, new THREE.Matrix4(), V(Math.cos(a) * r, 0, Math.sin(a) * r), V(Math.cos(a) * r, 0.42, Math.sin(a) * r), 0.006, 0x5a3b26, 5);
        return V(Math.cos(a) * r, 0.42, Math.sin(a) * r);
      });
      for (const [i, j] of [[0, 2], [1, 3], [0, 1], [2, 3]]) {
        const A = poles[i], B = poles[j], n = 14;
        let prev = A;
        for (let k = 1; k <= n; k++) {
          const t = k / n, p = A.clone().lerp(B, t);
          p.y -= Math.sin(Math.PI * t) * 0.1;
          rod(kit, new THREE.Matrix4(), prev, p, 0.0018, 0x2b2b2b, 3);
          if (k < n) kit.add(G.sphere(0.009, 6, 4), 0xffd38a, mat({ x: p.x, y: p.y - 0.01, z: p.z }), true);
          prev = p;
        }
      }
      kit.build(island);

      const s = new Kit(), heap = [];
      for (const p of scatter(rand, 8, 1.12, 1.5, 0.12, heap, [Math.PI - 0.7, Math.PI + 0.7])) strawberry(s, onRing(p.a, p.r, saucerY(p.r), 2, { ry: rand() * TAU }));
      for (const p of scatter(rand, 7, 1.1, 1.52, 0.08, heap, [Math.PI - 1, Math.PI + 1])) raspberry(s, onRing(p.a, p.r, saucerY(p.r), 2), rand);
      for (const p of scatter(rand, 10, 1.1, 1.52, 0.06, heap, [Math.PI - 1.1, Math.PI + 1.1])) {
        s.add(G.sphere(0.026, 8, 6), 0x3b3f78, mat({ x: p.x, y: saucerY(p.r) + 0.024, z: p.z, s: [1, 0.85, 1] }));
      }
      s.build(saucer);
    },
  },

  // San Francisco's Mission: painted ladies, Sutro Tower and the fog rolling in; Hedge's coffee van.
  mission: {
    color: 0x6b8fa8, skirt: ['#8fae5a', '#9b8b7b', '#85766a', '#706356', '#5d5146'],
    decorate({ island, saucer, root, islandR, clearR, rand, puff }) {
      const kit = new Kit();
      const a0 = rand() * TAU, r = islandR * 0.86;
      const colors = [0xe8b7c8, 0xa9d3c8, 0xf2d48f, 0xb9c7e8, 0xf0b48a, 0xc9e0a5, 0xd8b9e8];
      const step = 0.15 / r;
      for (let i = 0; i < 7; i++) victorian(kit, onRing(a0 + i * step, r, 0, 1.75), colors[i]);
      sutro(kit, onRing(a0 + Math.PI, islandR * 0.72, 0, 1.15));
      for (const a of [a0 + Math.PI * 0.55, a0 + Math.PI * 0.7, a0 + Math.PI * 1.45]) palm(kit, onRing(a, islandR * 0.88, 0, 0.45 + rand() * 0.2), rand);
      kit.build(island);

      const s = new Kit();
      van(s, onRing(Math.PI, 1.3, saucerY(1.3), 1.9));
      for (const da of [-0.36, 0.36]) {
        const M = onRing(Math.PI + da, 1.45, saucerY(1.45), 1.6);
        put(s, M, G.cyl(0.004, 0.004, 0.06, 5), 0x3a2a20);
        put(s, M, G.cyl(0.025, 0.025, 0.006, 10), 0x3a2a20, { y: 0.06 });
      }
      s.build(saucer);
      return fogBank(root, puff, rand);
    },
  },

  // Menlo Park: valley oaks, and Caltrain circling the saucer (the station is next door).
  menlo: {
    color: 0xe8e0d0, skirt: SOIL,
    decorate({ island, saucer, islandR, clearR, rand }) {
      const kit = new Kit(), taken = [];
      for (const p of scatter(rand, 10, Math.max(clearR, islandR * 0.4), islandR * 0.9, 0.13, taken)) oak(kit, onRing(p.a, p.r, 0, 1 + rand() * 0.6), rand);
      kit.build(island);

      const R = 1.32, y = saucerY(R) + 0.004, gauge = 1.4;
      const track = new Kit();
      for (const dr of [-0.034, 0.034]) track.add(new THREE.TorusGeometry(R + dr, 0.005, 4, 128).rotateX(Math.PI / 2), 0x8a8f94, mat({ y: y + 0.008 }));
      for (let i = 0; i < 90; i++) track.add(G.box(0.016, 0.006, 0.1), 0x6b4a32, onRing((i / 90) * TAU, R, y));
      track.build(saucer);

      const cars = [true, false, false].map((loco) => {
        const g = new THREE.Group();
        const k = new Kit();
        railcar(k, new THREE.Matrix4(), loco);
        k.build(g);
        g.scale.setScalar(gauge);
        saucer.add(g);
        return g;
      });
      return (t) => cars.forEach((g, i) => {
        const a = t * 0.3 - i * 0.29;
        g.position.set(Math.cos(a) * R, y + 0.012, Math.sin(a) * R);
        g.rotation.y = ringYaw(a);
      });
    },
  },
};
