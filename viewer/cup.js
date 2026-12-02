// Coffee-cup dioramas: a stylized mug whose coffee holds a round island of the city scene
// (one building plus the trees, street furniture and ground around it).
import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';

export const MUG_COLORS = [0x8c1515, 0x2f5d50, 0x1f3a5f, 0xc98b2b, 0x2b2b2b, 0xd9a6a0, 0x6b8fa8, 0xe8e0d0];

const H = 1.6, R0 = 0.82, R1 = 1.05, WALL = 0.07, COFFEE_Y = 1.5;
const profile = (t) => R0 + (R1 - R0) * Math.pow(t, 0.8) + 0.06 * Math.sin(Math.PI * t);
const heightAt = (t) => 0.1 + t * (H - 0.1);
const COFFEE_R = profile((COFFEE_Y - 0.1) / (H - 0.1)) - WALL;
const ISLAND_Y = H + 0.16; // the island rises just above the rim so it reads from across the table
const SOIL = ['#7fa650', '#8a5d3b', '#77502f', '#664328', '#56381f'];
export const SAUCER_R = 1.9;

export async function loadScene(name) {
  const [gltf, meta] = await Promise.all([
    new GLTFLoader().loadAsync(`${name}.glb?t=${Date.now()}`), // must match the JSON's triangle index
    fetch(`${name}.json`, { cache: 'no-cache' }).then((r) => r.json()),
  ]);
  gltf.scene.updateMatrixWorld(true);
  const meshes = new Map();
  gltf.scene.traverse((o) => {
    if (!o.isMesh) return;
    for (const n of [o.name, o.parent?.name]) if (n && !meshes.has(n)) meshes.set(n, o);
  });
  const geometries = new Map();
  const geometry = (n) => {
    if (!geometries.has(n)) {
      const m = meshes.get(n);
      geometries.set(n, m ? m.geometry.clone().applyMatrix4(m.matrixWorld) : null);
    }
    return geometries.get(n);
  };

  const anyBuilding = [...meshes.values()].find((m) => m.name.startsWith('osm_'));
  const palette = anyBuilding.material.clone();
  palette.map.magFilter = palette.map.minFilter = THREE.NearestFilter;
  palette.map.generateMipmaps = false;
  palette.emissiveIntensity = 0.15;

  // The ground texture's UVs are planar in (x, z): recover u, v = a*x + b*z + c from the terrain mesh.
  const tg = geometry('terrain');
  const tp = tg.attributes.position, tuv = tg.attributes.uv;
  const ids = [0, Math.floor(Math.sqrt(tp.count)) - 1, tp.count - 1];
  const A = new THREE.Matrix3().set(...ids.flatMap((i) => [tp.getX(i), tp.getZ(i), 1])).invert();
  const fit = (get) => new THREE.Vector3(...ids.map(get)).applyMatrix3(A);
  const uvFit = { u: fit((i) => tuv.getX(i)), v: fit((i) => tuv.getY(i)) };

  return { meta, geometry, palette, groundMap: meshes.get('terrain').material.map, uvFit };
}

export function createStage({ shadowExtent = 3, envIntensity = 0.6 } = {}) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(innerWidth, innerHeight);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  document.body.appendChild(renderer.domElement);

  const scene = new THREE.Scene();
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
  scene.environmentIntensity = envIntensity;
  scene.add(new THREE.HemisphereLight(0xfff4e6, 0xb08a6a, 1.1));
  const key = new THREE.DirectionalLight(0xffe7c8, 2.6);
  key.position.set(4, 7, 3).multiplyScalar(shadowExtent / 3);
  key.castShadow = true;
  key.shadow.mapSize.set(4096, 4096);
  key.shadow.bias = -0.0004;
  key.shadow.normalBias = 0.02;
  const e = shadowExtent;
  Object.assign(key.shadow.camera, { left: -e, right: e, top: e, bottom: -e, near: 0.5, far: 12 * e });
  scene.add(key);
  const rim = new THREE.DirectionalLight(0xffd2a8, 1.2);
  rim.position.set(-5, 3, -4);
  scene.add(rim);
  return { renderer, scene };
}

function labelTexture(text, color, circumference, height) {
  // Size the canvas to the band's real aspect ratio so letters aren't stretched.
  const h = 128;
  const w = Math.round((h * circumference) / height);
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const g = canvas.getContext('2d');
  g.fillStyle = '#f6efe4';
  g.fillRect(0, 0, w, h);
  g.fillStyle = color;
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  let size = 64;
  do { g.font = `600 ${size}px system-ui, sans-serif`; size -= 2; } while (g.measureText(text).width > w / 2 - 120 && size > 20);
  // Two copies around the cup, each centred in its half so the wrap is seamless.
  g.fillText(text, w / 4, h / 2 + 3);
  g.fillText(text, (3 * w) / 4, h / 2 + 3);
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  return tex;
}

let puffTexture = null;
function puffTex() {
  if (puffTexture) return puffTexture;
  const c = document.createElement('canvas');
  c.width = c.height = 128;
  const g = c.getContext('2d');
  const grad = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  grad.addColorStop(0, 'rgba(255,255,255,0.9)');
  grad.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = grad;
  g.fillRect(0, 0, 128, 128);
  return (puffTexture = new THREE.CanvasTexture(c));
}

let cremaTexture = null;
function cremaTex() {
  if (cremaTexture) return cremaTexture;
  const c = document.createElement('canvas');
  c.width = c.height = 512;
  const g = c.getContext('2d');
  const grad = g.createRadialGradient(256, 256, 40, 256, 256, 256);
  grad.addColorStop(0, '#3b2214');
  grad.addColorStop(0.62, '#4f2e1a');
  grad.addColorStop(0.86, '#a8754a');
  grad.addColorStop(1, '#c99b6b');
  g.fillStyle = grad;
  g.fillRect(0, 0, 512, 512);
  cremaTexture = new THREE.CanvasTexture(c);
  cremaTexture.colorSpace = THREE.SRGBColorSpace;
  return cremaTexture;
}

let oceanTexture = null;
function oceanTex() {
  if (oceanTexture) return oceanTexture;
  const c = document.createElement('canvas');
  c.width = c.height = 512;
  const g = c.getContext('2d');
  const grad = g.createRadialGradient(256, 256, 40, 256, 256, 256);
  grad.addColorStop(0, '#1d5a6e');
  grad.addColorStop(0.8, '#277e90');
  grad.addColorStop(0.93, '#5fbcc0');
  grad.addColorStop(1, '#eef7f2');
  g.fillStyle = grad;
  g.fillRect(0, 0, 512, 512);
  oceanTexture = new THREE.CanvasTexture(c);
  oceanTexture.colorSpace = THREE.SRGBColorSpace;
  return oceanTexture;
}

/** Layered earth for the island's side: a ragged grass lip over wavy strata. */
function skirtTex([lip, ...strata]) {
  const w = 1024, h = 96;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const g = c.getContext('2d');
  const wave = (x, k, phase) => Math.sin((x / w) * Math.PI * 2 * k + phase);
  strata.forEach((color, i) => {
    const y0 = 12 + (i * (h - 12)) / strata.length;
    g.fillStyle = color;
    g.beginPath();
    g.moveTo(0, h);
    for (let x = 0; x <= w; x += 8) g.lineTo(x, y0 + wave(x, 5, i * 2) * 2.5 + wave(x, 13, i) * 1.5);
    g.lineTo(w, h);
    g.fill();
  });
  for (let i = 0; i < 260; i++) {
    g.fillStyle = `rgba(40,25,15,${0.12 + Math.random() * 0.18})`;
    g.beginPath();
    g.arc(Math.random() * w, 18 + Math.random() * (h - 18), 1 + Math.random() * 2.2, 0, 7);
    g.fill();
  }
  g.fillStyle = lip;
  g.beginPath();
  g.moveTo(0, 0);
  for (let x = 0; x <= w; x += 4) g.lineTo(x, 10 + ((x / 4) % 2 ? 4 : 0) + wave(x, 9, 0) * 2);
  g.lineTo(w, 0);
  g.fill();
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.repeat.x = 2;
  return tex;
}

/**
 * Build one cup. Returns { root, hit, update(t), info, id }.
 * `root` sits on y=0 (the saucer's underside); `hit` is an invisible volume for picking.
 */
export function buildCup(scene, id, { radius = 70, color = MUG_COLORS[0], lift = 1.8, steam = 26, phase = 0, name, address, theme } = {}) {
  const { meta, geometry, palette, groundMap, uvFit } = scene;
  color = theme?.color ?? color;
  const info = { ...(meta.buildings[id] ?? {}) };
  if (name) info.name = name;
  if (address) info.address = address;
  const root = new THREE.Group();
  const spin = new THREE.Group();
  root.add(spin);

  const glaze = new THREE.MeshPhysicalMaterial({ color: 0xf6efe4, roughness: 0.22, clearcoat: 0.6 });
  const body = new THREE.MeshPhysicalMaterial({ color, roughness: 0.28, clearcoat: 0.8, clearcoatRoughness: 0.15 });

  // --- mug
  const outerPts = [new THREE.Vector2(0, 0.06), new THREE.Vector2(R0 - 0.08, 0.06), new THREE.Vector2(R0 - 0.02, 0.1)];
  for (let i = 0; i <= 24; i++) outerPts.push(new THREE.Vector2(profile(i / 24), heightAt(i / 24)));
  const outer = new THREE.Mesh(new THREE.LatheGeometry(outerPts, 96), body);
  const innerPts = [];
  for (let i = 24; i >= 0; i--) innerPts.push(new THREE.Vector2(profile(i / 24) - WALL, 0.25 + (i / 24) * (H - 0.25)));
  innerPts.push(new THREE.Vector2(0, 0.25));
  const innerMat = glaze.clone();
  innerMat.side = THREE.BackSide;
  const inner = new THREE.Mesh(new THREE.LatheGeometry(innerPts, 96), innerMat);
  const lip = new THREE.Mesh(new THREE.TorusGeometry(profile(1) - WALL / 2, WALL / 2, 12, 96), glaze);
  lip.rotation.x = Math.PI / 2;
  lip.position.y = H;

  const bandH = 0.22, rTop = profile(0.52) + 0.004, rBot = profile(0.38) + 0.004;
  const text = `${(info.name ?? 'Stanford').toUpperCase()}${info.address ? `  ·  ${info.address.toUpperCase()}` : ''}`;
  const hsl = new THREE.Color(color).getHSL({});
  const ink = hsl.l > 0.6 ? '#5a3b26' : `#${new THREE.Color(color).getHexString()}`;
  const band = new THREE.Mesh(
    new THREE.CylinderGeometry(rTop, rBot, bandH, 96, 1, true),
    new THREE.MeshPhysicalMaterial({
      roughness: 0.3, clearcoat: 0.6,
      map: labelTexture(text, ink, Math.PI * (rTop + rBot), bandH),
    }),
  );
  band.position.y = 0.1 + 0.45 * (H - 0.1);

  const handle = new THREE.Mesh(
    new THREE.TubeGeometry(new THREE.CubicBezierCurve3(
      new THREE.Vector3(profile(0.82) - 0.03, heightAt(0.82), 0),
      new THREE.Vector3(1.75, 1.45, 0),
      new THREE.Vector3(1.6, 0.45, 0),
      new THREE.Vector3(profile(0.25) - 0.03, heightAt(0.25), 0),
    ), 48, 0.085, 16, false),
    body,
  );
  const saucer = new THREE.Mesh(new THREE.LatheGeometry([
    [0, 0], [0.95, 0], [1.05, 0.03], [1.55, 0.1], [1.85, 0.2], [SAUCER_R, 0.23],
    [1.86, 0.25], [1.5, 0.16], [1.0, 0.1], [0.86, 0.12], [0, 0.12],
  ].map(([x, y]) => new THREE.Vector2(x, y)), 96), glaze);

  const cup = new THREE.Group();
  cup.position.y = 0.06;
  cup.add(outer, inner, lip, band, handle);
  for (const m of [outer, inner, lip, handle, saucer]) m.castShadow = m.receiveShadow = true;
  spin.add(saucer, cup);

  // --- coffee and ripples
  const coffee = new THREE.Mesh(
    new THREE.CircleGeometry(COFFEE_R + 0.01, 96),
    new THREE.MeshPhysicalMaterial({
      map: theme?.liquid === 'ocean' ? oceanTex() : cremaTex(), roughness: 0.12, clearcoat: 1, clearcoatRoughness: 0.05,
    }),
  );
  coffee.rotation.x = -Math.PI / 2;
  coffee.position.y = COFFEE_Y;
  coffee.receiveShadow = true;
  cup.add(coffee);
  const ripples = [];
  for (let i = 0; i < 3; i++) {
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.97, 1, 96),
      new THREE.MeshBasicMaterial({ color: theme?.liquid === 'ocean' ? 0xffffff : 0xe8c39a, transparent: true, depthWrite: false }),
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = COFFEE_Y + 0.003;
    ring.userData.phase = i / 3;
    cup.add(ring);
    ripples.push(ring);
  }

  // --- diorama: the building and its surroundings, sharing the scene's geometry buffers
  const bgeom = geometry(id);
  bgeom.computeBoundingBox();
  const center = bgeom.boundingBox.getCenter(new THREE.Vector3());
  const groundY = bgeom.boundingBox.min.y + 1.5; // the city model buries 1.5 m of foundation
  const islandR = COFFEE_R * 0.88;
  const s = islandR / radius;
  const diorama = new THREE.Group();
  diorama.position.y = ISLAND_Y;
  cup.add(diorama);

  const layer = (stretch) => {
    const g = new THREE.Group();
    g.scale.set(s, s * stretch, s);
    g.position.set(-center.x * s, -groundY * s * stretch, -center.z * s);
    diorama.add(g);
    return g;
  };
  const addMesh = (parent, geom) => {
    const m = new THREE.Mesh(geom, palette);
    m.castShadow = m.receiveShadow = true;
    parent.add(m);
  };
  addMesh(layer(lift), bgeom);

  // Whole trees and props standing on the island (scene x east / y north -> glTF x / -z).
  const subset = (name, index, margin) => {
    const src = geometry(name);
    if (!src || !index) return null;
    const ids = src.index.array;
    const out = [];
    for (const [start, count, x, y] of index) {
      if (Math.hypot(x - center.x, -y - center.z) > radius - margin) continue;
      for (let k = start * 3; k < (start + count) * 3; k++) out.push(ids[k]);
    }
    if (!out.length) return null;
    const g = new THREE.BufferGeometry();
    for (const [k, attr] of Object.entries(src.attributes)) g.setAttribute(k, attr);
    g.setIndex(out);
    return g;
  };
  const surroundings = layer(1.2);
  for (const g of [subset('trees', meta.tree_index, 3), subset('props', meta.prop_index, 1)]) {
    if (g) addMesh(surroundings, g);
  }

  const top = new THREE.CircleGeometry(islandR, 128).rotateX(-Math.PI / 2);
  const pos = top.attributes.position, uv = top.attributes.uv;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i) / s + center.x, z = pos.getZ(i) / s + center.z;
    uv.setXY(i, uvFit.u.x * x + uvFit.u.y * z + uvFit.u.z, uvFit.v.x * x + uvFit.v.y * z + uvFit.v.z);
  }
  const ground = new THREE.Mesh(top, new THREE.MeshStandardMaterial({ map: groundMap, roughness: 1 }));
  ground.receiveShadow = true;
  // The island's side runs down into the coffee and hides the buried foundations and trunks.
  const edgeH = ISLAND_Y - COFFEE_Y + 0.02;
  const edge = new THREE.Mesh(
    new THREE.CylinderGeometry(islandR, islandR * 1.03, edgeH, 128, 1, true),
    new THREE.MeshStandardMaterial({ map: skirtTex(theme?.skirt ?? SOIL), roughness: 0.95 }),
  );
  edge.position.y = -edgeH / 2 - 0.001;
  edge.castShadow = edge.receiveShadow = true;
  diorama.add(ground, edge);

  let themeUpdate = null;
  if (theme) {
    const size = bgeom.boundingBox.getSize(new THREE.Vector3());
    themeUpdate = theme.decorate({
      island: diorama, saucer: spin, cup, root, islandR,
      clearR: Math.min(islandR * 0.6, 0.5 * Math.hypot(size.x, size.z) * s + 0.03),
      coffeeY: COFFEE_Y, coffeeR: COFFEE_R, puff: puffTex(), rand: theme.rand ?? Math.random,
    });
  }

  // --- steam (doesn't spin with the cup)
  const puffs = [];
  for (let i = 0; i < steam; i++) {
    const p = new THREE.Sprite(new THREE.SpriteMaterial({ map: puffTex(), color: 0xfffdf8, transparent: true, depthWrite: false }));
    p.userData = { phase: i / steam, angle: Math.random() * Math.PI * 2, r: 0.2 + Math.random() * 0.55, wob: Math.random() * 6 };
    root.add(p);
    puffs.push(p);
  }

  const hit = new THREE.Mesh(new THREE.CylinderGeometry(SAUCER_R, SAUCER_R, 3, 24), new THREE.MeshBasicMaterial({ visible: false }));
  hit.position.y = 1.5;
  hit.userData.id = id;
  root.add(hit);

  function update(t) {
    spin.rotation.y = t * 0.25 + phase;
    cup.position.y = 0.06 + Math.sin(t * 1.3 + phase) * 0.004;
    for (const ring of ripples) {
      const p = (t * 0.22 + ring.userData.phase) % 1;
      ring.scale.setScalar(THREE.MathUtils.lerp(COFFEE_R * 0.89, COFFEE_R * 0.99, p));
      ring.material.opacity = 0.35 * Math.sin(Math.PI * p);
    }
    for (const puff of puffs) {
      const u = puff.userData;
      const p = (t * 0.09 + u.phase) % 1;
      const a = u.angle + p * 1.5;
      puff.position.set(
        Math.cos(a) * u.r * (1 + p * 0.6) + Math.sin(t * 0.8 + u.wob) * 0.12 * p,
        COFFEE_Y + 0.9 + p * 2.2,
        Math.sin(a) * u.r * (1 + p * 0.6),
      );
      puff.scale.setScalar(0.35 + p * 1.1);
      puff.material.opacity = 0.5 * Math.sin(Math.PI * p) * (1 - p * 0.4);
    }
    themeUpdate?.(t);
  }

  return { root, hit, update, info, id };
}
