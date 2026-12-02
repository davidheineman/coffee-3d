// A round café table of coffee-cup dioramas: hover to lift a cup, click for a Google Maps link.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';
import { buildCup, createStage, MUG_COLORS } from './cup.js';

function woodTexture() {
  const c = document.createElement('canvas');
  c.width = c.height = 1024;
  const g = c.getContext('2d');
  g.fillStyle = '#9a6a43';
  g.fillRect(0, 0, 1024, 1024);
  for (let i = 0; i < 260; i++) {
    const y = Math.random() * 1024, amp = 4 + Math.random() * 10, freq = 0.004 + Math.random() * 0.006;
    g.strokeStyle = Math.random() < 0.5 ? `rgba(70,40,20,${0.05 + Math.random() * 0.12})` : `rgba(200,150,105,${0.05 + Math.random() * 0.1})`;
    g.lineWidth = 1 + Math.random() * 3;
    g.beginPath();
    for (let x = 0; x <= 1024; x += 16) g.lineTo(x, y + Math.sin(x * freq + i) * amp);
    g.stroke();
  }
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

/**
 * entries: [{ data (from loadScene), id, name?, address?, maps? }]
 * `maps` is a Google Maps search query; defaults to the building's coordinates.
 */
export function setupTable(entries) {
  const ringR = Math.max(3.6, (entries.length * 4.1) / (2 * Math.PI));
  const tableR = ringR + 2.8;
  const k = tableR / 6.4;

  const { renderer, scene } = createStage({ shadowExtent: tableR + 0.6 });
  const labels = new CSS2DRenderer();
  labels.setSize(innerWidth, innerHeight);
  Object.assign(labels.domElement.style, { position: 'absolute', top: '0', pointerEvents: 'none' });
  document.body.appendChild(labels.domElement);

  const camera = new THREE.PerspectiveCamera(30, innerWidth / innerHeight, 0.1, 300);
  // Back the camera off in narrow windows so the whole table still fits across.
  const fit = () => Math.max(1, 1.15 / camera.aspect);
  camera.position.set(0, 13, 15.5).multiplyScalar(k * fit());
  const controls = new OrbitControls(camera, renderer.domElement);
  const home = new THREE.Vector3(0, 0.9, 0.4 * k);
  controls.target.copy(home);
  controls.enableDamping = true;
  controls.enablePan = false;
  controls.minDistance = 4;
  controls.maxDistance = 32 * k * fit();
  controls.maxPolarAngle = Math.PI / 2 - 0.12;

  const top = new THREE.Mesh(
    new THREE.CylinderGeometry(tableR, tableR, 0.3, 128),
    [
      new THREE.MeshStandardMaterial({ color: 0x6e4627, roughness: 0.6 }),
      new THREE.MeshPhysicalMaterial({ map: woodTexture(), roughness: 0.45, clearcoat: 0.5, clearcoatRoughness: 0.3 }),
      new THREE.MeshStandardMaterial({ color: 0x5a381e }),
    ],
  );
  top.position.y = -0.15;
  top.receiveShadow = true;
  const stem = new THREE.Mesh(new THREE.CylinderGeometry(0.5, 0.7, 6, 32), new THREE.MeshStandardMaterial({ color: 0x5a381e, roughness: 0.6 }));
  stem.position.y = -3.3;
  // Everything on the table turns together so a selected cup can be brought round to the front.
  const world = new THREE.Group();
  world.add(top, stem);
  scene.add(world);

  const cups = entries.map((entry, i) => {
    const cup = buildCup(entry.data, entry.id, {
      color: MUG_COLORS[i % MUG_COLORS.length], steam: 10, phase: i * 1.3, name: entry.name, address: entry.address,
      theme: entry.theme, radius: entry.radius,
    });
    cup.maps = entry.maps;
    cup.turn = (i / entries.length) * Math.PI * 2; // table rotation that puts this cup at the front
    const a = Math.PI / 2 + cup.turn;
    cup.home = new THREE.Vector3(Math.cos(a) * ringR, 0, Math.sin(a) * ringR);
    cup.root.position.copy(cup.home);
    cup.scale = 1;
    const tag = document.createElement('div');
    tag.className = 'tag';
    tag.textContent = cup.info.name ?? 'Building';
    cup.tag = tag;
    const label = new CSS2DObject(tag);
    label.position.set(0, 2.6, 0);
    cup.root.add(label);
    world.add(cup.root);
    return cup;
  });

  // --- hover and click
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  let hovered = null, selected = null, down = null;
  const refreshTags = () => cups.forEach((c) => c.tag.classList.toggle('hot', c === hovered || c === selected));
  renderer.domElement.addEventListener('pointermove', (e) => {
    pointer.set((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
    raycaster.setFromCamera(pointer, camera);
    const hit = raycaster.intersectObjects(cups.map((c) => c.hit), false)[0];
    hovered = hit ? cups.find((c) => c.hit === hit.object) : null;
    renderer.domElement.style.cursor = hovered ? 'pointer' : '';
    refreshTags();
  });
  renderer.domElement.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; });
  renderer.domElement.addEventListener('pointerup', (e) => {
    if (down && Math.hypot(e.clientX - down[0], e.clientY - down[1]) <= 5) select(hovered);
  });

  const card = document.getElementById('card');
  card.querySelector('.close').addEventListener('click', () => select(null));
  addEventListener('keydown', (e) => {
    if (e.key === 'Escape') select(null);
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (step) {
      const i = selected ? cups.indexOf(selected) : step > 0 ? -1 : 0;
      select(cups[THREE.MathUtils.euclideanModulo(i + step, cups.length)]);
    }
  });

  // --- camera moves: turn the table and fly the camera together, then hand back to OrbitControls
  const clock = new THREE.Clock();
  const homePose = { pos: camera.position.clone(), target: home.clone() };
  let fly = null;
  function flyTo(pos, target, angle) {
    fly = {
      t0: clock.getElapsedTime(),
      from: { pos: camera.position.clone(), target: controls.target.clone(), angle: world.rotation.y },
      to: { pos, target, angle },
    };
  }

  function select(cup) {
    if (cup === selected) return;
    selected = cup;
    refreshTags();
    if (!cup) {
      card.classList.remove('open');
      flyTo(homePose.pos, homePose.target, world.rotation.y);
      return;
    }
    const delta = THREE.MathUtils.euclideanModulo(cup.turn - world.rotation.y + Math.PI, Math.PI * 2) - Math.PI;
    const front = new THREE.Vector3(0, 1.5, ringR);
    flyTo(front.clone().add(new THREE.Vector3(0, 4.6, 5.4).multiplyScalar(fit())), front, world.rotation.y + delta);
    const b = cup.info;
    document.getElementById('card-name').textContent = b.name ?? 'Unnamed building';
    document.getElementById('card-address').textContent = b.address ?? '';
    const query = cup.maps ?? `${b.lat.toFixed(6)},${b.lon.toFixed(6)}`;
    document.getElementById('card-maps').href = `https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(query)}`;
    card.classList.add('open');
  }

  // --- animate
  renderer.setAnimationLoop(() => {
    const t = clock.getElapsedTime();
    for (const c of cups) {
      const target = c === hovered || c === selected ? 1.1 : 1;
      c.scale += (target - c.scale) * 0.15;
      c.root.scale.setScalar(c.scale);
      c.root.position.y = c.home.y + (c.scale - 1) * 1.2;
      c.update(t);
    }
    if (fly) {
      const u = Math.min(1, (t - fly.t0) / 1.6);
      const e = u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
      camera.position.lerpVectors(fly.from.pos, fly.to.pos, e);
      controls.target.lerpVectors(fly.from.target, fly.to.target, e);
      world.rotation.y = THREE.MathUtils.lerp(fly.from.angle, fly.to.angle, e);
      if (u === 1) fly = null;
    }
    controls.update();
    renderer.render(scene, camera);
    labels.render(scene, camera);
  });

  addEventListener('resize', () => {
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(innerWidth, innerHeight);
    labels.setSize(innerWidth, innerHeight);
  });
}
