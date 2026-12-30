// The walkable miniature town. Small models of the trees, buildings, cars and hedges found in the scan
// (coolpath3d/miniature.py), lit by the sun at the time chosen in the panel. Tile metres, z up.
import * as THREE from "three";
import { OrbitControls } from "./vendor/OrbitControls.js";
import { FAMILY, makeCharacter, portraits, turnTo } from "./family.js";
import { makeNeighbours } from "./neighbours.js";
import { U, textured, foliage, broadleafCrown, coniferCrown, hedgeTuft, makeSky, plants, lamps, birds } from "./scenery.js";

const BODY = 0.4, RUN = 2;                                // run = twice the speed on the slider
const WALLS = ["#f3dfb4", "#a9cfe0", "#f4efe3", "#bcd6a8", "#f0bfa0", "#e9dcc6", "#c9d6ea", "#f6d98c", "#dba48a"];
const SHUTTERS = ["#2f6b8f", "#b5443c", "#2f6b4a", "#3a4a63", "#7b4b94", "#1f7a78"];
const ROOFS = ["#a8523e", "#5d6a75", "#94694a", "#475a66", "#b5633f", "#7a6a5c"];
const CARS = ["#d9534f", "#3f7fb5", "#f4f4f0", "#33383d", "#f2b632", "#9aa5ab", "#5a9367", "#c8cdd0", "#7b4b94"];
const LEAF = ["#6dbb3f", "#7fca48", "#58a83c", "#93d155", "#b5d44c", "#4f9c45"], NEEDLE = ["#2f8052", "#3b9159", "#287049", "#4b9a5c"];
const pickFrom = (list, i) => list[(i * 7919 + 13) % list.length];
const rand = (i) => { const s = Math.sin(i * 127.1 + 311.7) * 43758.5453; return s - Math.floor(s); };
const rgb = (hex) => { const c = new THREE.Color(hex); return [c.r, c.g, c.b]; };

/** Join geometries into one, each painted a flat colour (white = takes the instance colour). */
function join(parts) {
  const pos = [], col = [];
  for (const [g, hex] of parts) {
    const p = (g.index ? g.toNonIndexed() : g).attributes.position, c = rgb(hex);
    for (let i = 0; i < p.count; i++) { pos.push(p.getX(i), p.getY(i), p.getZ(i)); col.push(...c); }
  }
  return solid(pos, col);
}
function solid(pos, col) {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute("color", new THREE.Float32BufferAttribute(col, 3));
  g.computeVertexNormals();
  return g;
}
const paint3 = (extra = {}) => new THREE.MeshLambertMaterial({ vertexColors: true, ...extra });
const shiny = () => new THREE.MeshPhongMaterial({ vertexColors: true, specular: "#9fb4c4", shininess: 70 });

/** items -> one InstancedMesh. place(item, i) returns { p:[x,y,z], a:angle, s:[sx,sy,sz], c:colour }. */
function instances(geom, items, place, material = paint3()) {
  const mesh = new THREE.InstancedMesh(geom, material, items.length), o = new THREE.Object3D(), c = new THREE.Color();
  items.forEach((it, i) => {
    const q = place(it, i);
    o.position.set(...q.p); o.rotation.set(0, 0, q.a || 0); o.scale.set(...q.s); o.updateMatrix();
    mesh.setMatrixAt(i, o.matrix); mesh.setColorAt(i, c.set(q.c || "#ffffff"));
  });
  mesh.castShadow = mesh.receiveShadow = true; mesh.frustumCulled = false;
  return mesh;
}

// ---------- the little models ----------
const upright = (g) => g.rotateX(Math.PI / 2);          // three.js cones stand on y, our world stands on z
function car(van) {                                      // unit box: 1 long (x), 1 wide (y), 1 high (z)
  const box = (l, w, h, x, z, topL = 1, topW = 1) => {
    const g = new THREE.BoxGeometry(l, w, h), p = g.attributes.position;
    for (let i = 0; i < p.count; i++) if (p.getZ(i) > 0) { p.setX(i, p.getX(i) * topL); p.setY(i, p.getY(i) * topW); }
    return g.translate(x, 0, z);
  };
  const parts = van
    ? [[box(1, 0.96, 0.4, 0, 0.36), "#ffffff"], [box(0.95, 0.94, 0.26, -0.01, 0.69, 0.95, 0.94), "#39464f"], [box(0.9, 0.88, 0.16, -0.01, 0.9), "#ffffff"]]
    : [[box(1, 0.96, 0.36, 0, 0.4), "#ffffff"], [box(0.62, 0.88, 0.32, -0.04, 0.74, 0.76, 0.86), "#39464f"], [box(0.46, 0.74, 0.08, -0.04, 0.94), "#ffffff"]];
  for (const x of [-0.31, 0.31]) for (const y of [-0.42, 0.42])
    parts.push([new THREE.CylinderGeometry(0.5, 0.5, 1, 12).scale(0.14, 0.14, 0.44).translate(x, y, 0.22), "#22262a"]);
  for (const y of [-0.32, 0.32]) parts.push([box(0.02, 0.18, 0.1, 0.5, 0.45).translate(0, y, 0), "#fff3c4"], [box(0.02, 0.18, 0.1, -0.5, 0.45).translate(0, y, 0), "#c0392b"]);
  return join(parts);
}
function hereMarker() {                                  // floats over you in the view from above
  return new THREE.Mesh(new THREE.ConeGeometry(1.1, 2.6, 4).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: "#f2b632" }));
}

/** Walls, roofs, windows and doors for every wing of every building. */
function buildings(wings, groundZ, roads) {
  const wp = [], wc = [], rp = [], rc = [], glass = [], doors = [];
  const inside = (b, x, y, pad) => {
    const dx = x - b.x, dy = y - b.y, c = Math.cos(b.angle), s = Math.sin(b.angle);
    return Math.abs(dx * c + dy * s) < b.length / 2 + pad && Math.abs(-dx * s + dy * c) < b.width / 2 + pad;
  };
  const doorAt = new Map();
  for (const b of wings) {
    const ca = Math.cos(b.angle), sa = Math.sin(b.angle), L = b.length / 2, W = b.width / 2;
    const at = (u, v) => [b.x + u * ca - v * sa, b.y + u * sa + v * ca];
    const eave = b.z + b.eave, ridge = b.z + b.ridge, wall = rgb(pickFrom(WALLS, b.b)), roof = rgb(pickFrom(ROOFS, b.b));
    const tri = (pos, col, c, ...pts) => { for (const [u, v, z] of pts) { pos.push(...at(u, v), z); col.push(...c); } };
    const quad = (pos, col, c, p, q, r, s) => tri(pos, col, c, p, q, r, p, r, s);
    const corners = [[-L, -W], [L, -W], [L, W], [-L, W]];
    let low = b.z; for (const [u, v] of corners) low = Math.min(low, groundZ(...at(u, v)));
    for (let i = 0; i < 4; i++) {
      const [a, c] = [corners[i], corners[(i + 1) % 4]];
      quad(wp, wc, wall, [...a, low - 0.5], [...c, low - 0.5], [...c, eave - 0.1], [...a, eave - 0.1]);   // stop just under the roof
      // windows, except where another wing covers the wall
      const len = Math.hypot(c[0] - a[0], c[1] - a[1]), n = Math.floor(len / 2.9), nu = (c[1] - a[1]) / len, nv = -(c[0] - a[0]) / len;
      const floors = b.eave > 4.4 ? [1.5, 4.0] : [1.5];
      for (let k = 0; k < n; k++) {
        const t = (k + 0.5) / n, u = a[0] + (c[0] - a[0]) * t, v = a[1] + (c[1] - a[1]) * t, [x, y] = at(u + nu * 0.03, v + nv * 0.03);
        if (wings.some(o => o !== b && inside(o, x, y, 0.15))) continue;
        const angle = b.angle + Math.atan2(nv, nu);
        let near = 1e9; for (const [rx, ry] of roads) near = Math.min(near, Math.hypot(rx - x, ry - y));
        const d = doorAt.get(b.b); if (!d || near < d.near) doorAt.set(b.b, { near, x, y, angle, z: b.z, b: b.b });
        for (const f of floors) if (f + 0.6 < b.eave) glass.push({ x, y, z: b.z + f, angle, b: b.b, ground: f < 2 });
      }
    }
    const o = 0.4, l = L + o, w = W + o, rise = ridge - eave, drop = b.roof === "flat" ? 0 : Math.min(0.35, rise * o / Math.max(W, 1));
    const e = eave - drop, A = [-l, -w, e], B = [l, -w, e], C = [l, w, e], D = [-l, w, e];
    if (b.roof === "flat") {
      const t = Math.max(ridge, eave + 0.3), top = [A, B, C, D].map(([u, v]) => [u, v, t]);
      quad(rp, rc, roof, ...top);
      [A, B, C, D].forEach((p, i, all) => { const q = all[(i + 1) % 4]; quad(rp, rc, roof, p, q, [q[0], q[1], t], [p[0], p[1], t]); });
    } else {
      const inset = b.roof === "hip" ? Math.min(w, l - 0.01) : 0, P = [-l + inset, 0, ridge], Q = [l - inset, 0, ridge];
      quad(rp, rc, roof, A, B, Q, P); quad(rp, rc, roof, C, D, P, Q);
      if (b.roof === "hip") { tri(rp, rc, roof, B, C, Q); tri(rp, rc, roof, D, A, P); }
      else { tri(wp, wc, wall, [L, -W, eave - 0.1], [L, W, eave - 0.1], [L, 0, ridge - 0.1]); tri(wp, wc, wall, [-L, W, eave - 0.1], [-L, -W, eave - 0.1], [-L, 0, ridge - 0.1]); }
    }
    quad(rp, rc, roof, D, C, B, A);                      // underside, so low sun does not leak in
  }
  for (const d of doorAt.values()) doors.push(d);
  const g = new THREE.Group();
  for (const [p, c, kind] of [[wp, wc, "wall"], [rp, rc, "roof"]]) {
    const m = new THREE.Mesh(solid(p, c), textured(paint3({ side: THREE.DoubleSide }), kind)); m.castShadow = m.receiveShadow = true; g.add(m);
  }
  const isDoor = (q) => doors.some(d => Math.hypot(d.x - q.x, d.y - q.y) < 0.1);
  const pane = join([[new THREE.BoxGeometry(0.1, 1.36, 1.3), "#fbf8ef"], [new THREE.BoxGeometry(0.14, 1.12, 1.06), "#6f93a6"]]);
  const door = join([[new THREE.BoxGeometry(0.12, 1.3, 2.3), "#fbf8ef"], [new THREE.BoxGeometry(0.18, 1.0, 2.14), "#ffffff"]]);
  g.add(instances(pane, glass.filter(q => !(q.ground && isDoor(q))), q => ({ p: [q.x, q.y, q.z], a: q.angle, s: [1, 1, 1] }), textured(paint3(), "window")));
  const seen = glass.filter(q => !(q.ground && isDoor(q))), side = join([[new THREE.BoxGeometry(0.07, 0.34, 1.3).translate(0.02, 0.88, 0), "#ffffff"], [new THREE.BoxGeometry(0.07, 0.34, 1.3).translate(0.02, -0.88, 0), "#ffffff"]]);
  g.add(instances(side, seen.filter(q => q.b % 3), q => ({ p: [q.x, q.y, q.z], a: q.angle, s: [1, 1, 1], c: pickFrom(SHUTTERS, q.b) })));
  // window boxes full of flowers
  const ball = (x, y, r, c) => [new THREE.IcosahedronGeometry(r, 0).translate(x, y, 0.16), c], pot = join([[new THREE.BoxGeometry(0.24, 1.2, 0.18).translate(0.15, 0, 0), "#8a5a3a"], ...[-0.5, -0.3, -0.1, 0.1, 0.3, 0.5].flatMap((y, i) => [ball(0.13, y, 0.11, "#4f9c3a"), ball(0.21, y + 0.06, 0.075, ["#ff4f79", "#ffd93b", "#ffffff"][i % 3]), ball(0.1, y - 0.04, 0.07, ["#ff7b54", "#ff4f79", "#c86bff"][i % 3])])]);
  g.add(instances(pot, seen.filter((q, i) => q.ground && (i + q.b) % 2), q => ({ p: [q.x, q.y, q.z - 0.75], a: q.angle, s: [1, 1, 1] })));
  g.add(instances(door, doors, (q, i) => ({ p: [q.x, q.y, q.z + 1.1], a: q.angle, s: [1, 1, 1], c: pickFrom(["#1f5c3a", "#a5473d", "#2f5f8a", "#6b4a35"], i) })));
  g.userData.doors = doors.map((d) => ({ ...d }));
  return g;
}

/** Lawn, parks, streets and street names, painted once from the map. */
function groundPicture(meta, px) {
  const S = meta.size, k = px / S, cv = document.createElement("canvas"); cv.width = cv.height = px;
  const c = cv.getContext("2d"), X = (p) => p[0] * k, Y = (p) => px - p[1] * k;
  c.fillStyle = "#8cc751"; c.fillRect(0, 0, px, px);
  for (let i = 0; i < 9000; i++) { c.fillStyle = i % 2 ? "#79b84455" : "#a2d86455"; c.beginPath(); c.arc(rand(i) * px, rand(i + 0.5) * px, (0.3 + rand(i + 0.2)) * k, 0, 7); c.fill(); }
  const trace = (xy) => { c.beginPath(); xy.forEach((p, i) => i ? c.lineTo(X(p), Y(p)) : c.moveTo(X(p), Y(p))); };
  for (const f of meta.map) {
    const park = /leisure=park|landuse=(grass|recreation|forest)|leisure=(pitch|playground)|natural=wood/.test(f.kind);
    if (park || /amenity=(school|parking)/.test(f.kind)) { trace(f.xy); c.fillStyle = park ? "#7fc24a" : /parking/.test(f.kind) ? "#a9a7a0" : "#9ccc62"; c.fill(); }
  }
  c.lineCap = c.lineJoin = "round";
  const roads = meta.map.filter(f => f.kind.startsWith("highway")), foot = (f) => /footway|path|cycleway|steps|pedestrian/.test(f.kind);
  const wide = (f) => /tertiary|secondary|primary|trunk/.test(f.kind) ? 11 : /service|track/.test(f.kind) ? 4 : 8;
  const line = (f, w, style, dash) => { trace(f.xy); c.lineWidth = w * k; c.strokeStyle = style; c.setLineDash(dash ? dash.map(d => d * k) : []); c.stroke(); };
  for (const f of roads) if (!foot(f)) line(f, wide(f) + (wide(f) > 4 ? 3.6 : 0.5), "#d3ccbd");
  for (const f of roads) if (foot(f)) line(f, 2, "#d9cdb4");
  for (const f of roads) if (!foot(f)) line(f, wide(f), "#66696d");
  for (const f of roads) if (!foot(f) && wide(f) > 4) { c.lineCap = "butt"; line(f, 0.16, "#f4efdf", [2.4, 3]); c.lineCap = "round"; }
  c.setLineDash([]); c.textAlign = "center"; c.textBaseline = "middle"; c.fillStyle = "#f4efdfcc"; c.font = `700 ${1.7 * k}px "Segoe UI", system-ui, sans-serif`;
  for (const f of roads) if (f.name && !foot(f)) for (let i = 0; i + 1 < f.xy.length; i++) {
    const [a, b] = [f.xy[i], f.xy[i + 1]], d = Math.hypot(b[0] - a[0], b[1] - a[1]), n = Math.floor(d / 38);
    for (let j = 0; j < n; j++) {
      const t = (j + 0.5) / n, p = [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
      let ang = Math.atan2(-(b[1] - a[1]), b[0] - a[0]); if (j % 2) ang += Math.PI;   // readable from both ends
      c.save(); c.translate(X(p), Y(p)); c.rotate(ang); c.fillText(f.name, 0, 2 * k); c.restore();
    }
  }
  return cv;
}
/** A path from every front door to its street, and a look-up of where the lawn is. */
function gardenPaths(cv, S, doors, streets) {
  const c = cv.getContext("2d"), px = cv.width, k = px / S, spots = []; c.lineCap = "butt";
  for (const d of doors) {
    let best = null, near = 28; for (const [x, y, name, w] of streets) { const q = Math.hypot(x - d.x, y - d.y); if (name && w && q < near) { near = q; best = [x, y, w]; } } if (!best) continue;
    const t = 1 - (best[2] / 2 + 1.7) / near, e = [d.x + (best[0] - d.x) * t, d.y + (best[1] - d.y) * t], o = [d.x + Math.cos(d.angle) * 1.6, d.y + Math.sin(d.angle) * 1.6]; if (t < 0.1) continue;
    for (const [w, col] of [[1.5, "#b9ad97"], [1.25, "#e3d8c2"]]) { c.strokeStyle = col; c.lineWidth = w * k; c.setLineDash(w < 1.4 ? [0.8 * k, 0.08 * k] : []); c.beginPath(); c.moveTo(d.x * k, px - d.y * k); c.lineTo(o[0] * k, px - o[1] * k); c.lineTo(e[0] * k, px - e[1] * k); c.stroke(); }
    spots.push(e);
  }
  c.setLineDash([]); const s = document.createElement("canvas"); s.width = s.height = 1024; const q = s.getContext("2d", { willReadFrequently: true }); q.drawImage(cv, 0, 0, 1024, 1024); const data = q.getImageData(0, 0, 1024, 1024).data;
  return { ends: spots, isLawn: (x, y) => { const i = (Math.floor((1 - y / S) * 1023) * 1024 + Math.floor(x / S * 1023)) * 4; return data[i + 1] > data[i] + 22; } };
}

// ---------- the view ----------
export async function makeWalk({ meta, view, N, E, colors, onPick, isPicking, onStatus }) {
  const mini = await (await fetch("miniature.json")).json(), S = meta.size;
  const renderer = new THREE.WebGLRenderer({ antialias: true, stencil: true, powerPreference: "high-performance" });
  let sharp = Math.min(devicePixelRatio, 1.5); renderer.setPixelRatio(sharp); view.appendChild(renderer.domElement);
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.shadowMap.autoUpdate = false;                 // nothing moves but the sun, so redraw shadows only then
  const scene = new THREE.Scene(); scene.background = new THREE.Color("#cfe6f3"); scene.fog = new THREE.Fog("#cfe6f3", 90, 420);
  const camera = new THREE.PerspectiveCamera(62, 1, 0.1, 2000); camera.up.set(0, 0, 1);
  const orbit = new OrbitControls(camera, renderer.domElement);
  orbit.enableDamping = true; orbit.maxPolarAngle = 1.45; orbit.minDistance = 15; orbit.maxDistance = 420; orbit.enabled = false;

  // ground: the scan's own heights, smoothed a little so that lawns do not look like stairs
  let g = meta.ground.map(r => Float32Array.from(r)); const gs = meta.ground_step * meta.cell, nx = g.length, ny = g[0].length;
  for (let pass = 0; pass < 3; pass++) g = g.map((row, i) => row.map((_, j) => {
    let s = 0, n = 0; for (let a = -1; a < 2; a++) for (let b = -1; b < 2; b++) { const v = g[i + a]?.[j + b]; if (v !== undefined) { s += v; n++; } } return s / n; }));
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const groundZ = (x, y) => {
    const fx = clamp(x / gs - 0.5, 0, nx - 1.001), fy = clamp(y / gs - 0.5, 0, ny - 1.001), i = Math.floor(fx), j = Math.floor(fy), a = fx - i, b = fy - j;
    return (g[i][j] * (1 - a) + g[i + 1][j] * a) * (1 - b) + (g[i][j + 1] * (1 - a) + g[i + 1][j + 1] * a) * b;
  };
  const cells = Math.ceil(S / gs), land = new THREE.PlaneGeometry(S, S, cells, cells).translate(S / 2, S / 2, 0), lp = land.attributes.position;
  let lowest = 1e9;
  for (let i = 0; i < lp.count; i++) { const z = groundZ(lp.getX(i), lp.getY(i)); lp.setZ(i, z); lowest = Math.min(lowest, z); }
  land.computeVertexNormals();
  const picture = groundPicture(meta, Math.min(4096, renderer.capabilities.maxTextureSize)), tex = new THREE.CanvasTexture(picture);
  tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
  const landMesh = new THREE.Mesh(land, textured(new THREE.MeshLambertMaterial({ map: tex }), "ground")); landMesh.receiveShadow = true; scene.add(landMesh);
  // the model's wooden base: a skirt around the edge
  const skirt = [], edge = [], M = 60, foot = lowest - 6;
  for (let i = 0; i < M; i++) edge.push([S * i / M, 0]); for (let i = 0; i < M; i++) edge.push([S, S * i / M]);
  for (let i = 0; i < M; i++) edge.push([S - S * i / M, S]); for (let i = 0; i < M; i++) edge.push([0, S - S * i / M]);
  edge.forEach((p, i) => { const q = edge[(i + 1) % edge.length], a = [...p, foot], b = [...q, foot], c = [...q, groundZ(...q)], d = [...p, groundZ(...p)]; skirt.push(...a, ...b, ...c, ...a, ...c, ...d); });
  scene.add(new THREE.Mesh(solid(skirt, skirt.map((_, i) => rgb("#a98a66")[i % 3])), paint3({ side: THREE.DoubleSide })));

  const roadPts = [];
  for (const f of meta.map) if (f.kind.startsWith("highway")) for (let i = 0; i + 1 < f.xy.length; i++) {
    const [a, b] = [f.xy[i], f.xy[i + 1]], n = Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / 4);
    for (let k = 0; k <= n; k++) roadPts.push([a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n, f.name, /footway|path|cycleway|steps|pedestrian|service|track/.test(f.kind) ? 0 : /tertiary|secondary|primary|trunk/.test(f.kind) ? 11 : 8]);
  }
  const town = new THREE.Group(); scene.add(town);
  const houses = buildings(mini.buildings, groundZ, roadPts); town.add(houses);
  // the scan shuffles trees; one that landed on a house has no trunk to stand on, so it is left out here
  const trees = mini.trees.filter(t => !t.roof);
  const trunk = join([[upright(new THREE.CylinderGeometry(0.7, 1, 1, 7)).translate(0, 0, 0.5), "#8a6548"]]);
  const trunkR = (t) => clamp(t.height * 0.02, 0.1, 0.4);
  town.add(instances(trunk, trees, t => ({ p: [t.x, t.y, groundZ(t.x, t.y) - 0.2], s: [trunkR(t), trunkR(t), t.base + 0.45 * (t.height - t.base)] })));
  for (const [geom, list, shades] of [[coniferCrown(), trees.filter(t => t.conifer), NEEDLE], [broadleafCrown(), trees.filter(t => !t.conifer), LEAF]])
    town.add(instances(geom, list, (t, i) => ({ p: [t.x, t.y, groundZ(t.x, t.y) + t.base], a: rand(i) * 6.28, s: [t.r, t.r, t.height - t.base], c: pickFrom(shades, i) }), foliage()));
  town.add(instances(hedgeTuft(), mini.hedges, ([x, y, , h], i) => ({
    p: [x, y, groundZ(x, y) + h * 0.3], a: rand(i) * 6.28, s: [0.8, 0.8, h * 0.7], c: pickFrom(["#6fb044", "#7fbe4c", "#5f9f3f", "#8cc653"], i) }), foliage()));
  for (const van of [false, true])
    town.add(instances(car(van), mini.cars.filter(c => (c.height > 2.15) === van), (c, i) => ({
      p: [c.x, c.y, groundZ(c.x, c.y)], a: c.angle, s: [c.length, c.width, c.height], c: pickFrom(CARS, i + (van ? 5 : 0)) }), shiny()));

  // ---------- sun ----------
  const air = makeSky(scene), sky = new THREE.HemisphereLight("#dcecff", "#a8b48a", 1.5), sun = new THREE.DirectionalLight("#fff1d0", 3), R = S * 0.74;
  sun.castShadow = true; sun.shadow.mapSize.setScalar(Math.min(4096, renderer.capabilities.maxTextureSize));
  Object.assign(sun.shadow.camera, { left: -R, right: R, top: R, bottom: -R, near: 1, far: 1000 });
  sun.shadow.normalBias = 0.12; sun.shadow.bias = -0.0004; sun.target.position.set(S / 2, S / 2, lowest);
  const ball = new THREE.Mesh(new THREE.SphereGeometry(14, 24, 16), new THREE.MeshBasicMaterial({ color: "#fff3c0", fog: false }));
  scene.add(sky, sun, sun.target, ball);
  let now = null; const sunDir = new THREE.Vector3(0, 0, 1), mix = (a, b, t) => new THREE.Color(a).lerp(new THREE.Color(b), clamp(t, 0, 1));
  function paint(r) {
    now = r;
    const a = THREE.MathUtils.degToRad(r.azimuth), h = THREE.MathUtils.degToRad(r.elevation), up = r.elevation > 0, day = r.elevation / 18;
    sunDir.set((Math.cos(a) * N[0] + Math.sin(a) * E[0]) * Math.cos(h), (Math.cos(a) * N[1] + Math.sin(a) * E[1]) * Math.cos(h), Math.sin(h));
    sun.position.copy(sun.target.position).addScaledVector(sunDir, 500);
    sun.visible = ball.visible = up;
    sun.color = mix("#ffb066", "#fff1d0", day); sun.intensity = 1.9 + 0.7 * clamp(day, 0, 1);
    sky.intensity = up ? 1.15 + 0.35 * clamp(day, 0, 1) : 0.75; sky.color = up ? mix("#c9cbe6", "#dcecff", day) : new THREE.Color("#7f93c9");
    const haze = up ? mix("#ffc890", "#cfe9f7", day) : mix("#1b2745", "#c98f8a", 1 + r.elevation / 9);
    air.low.copy(haze); air.top.copy(up ? mix("#5a7fbd", "#2583d8", day) : mix("#0b1230", "#4a5a94", 1 + r.elevation / 9)); scene.fog.color.copy(haze);
    U.night.value = clamp((3 - r.elevation) / 7, 0, 1); U.sun.value.copy(sunDir); lampLight(U.night.value);
    renderer.shadowMap.needsUpdate = true; status();
  }

  // ---------- routes and pins ----------
  const routeGroup = new THREE.Group(), pinGroup = new THREE.Group(); scene.add(routeGroup, pinGroup);
  let path = null;
  const empty = (group) => { for (const m of [...group.children]) { group.remove(m); m.geometry.dispose(); } };
  function routes(cur) {
    empty(routeGroup); path = cur.layer[cur.selected]?.path_xy || null;
    colors.forEach((r, i) => {
      const xy = cur.layer[r.key]?.path_xy; if (!xy || xy.length < 2) return;
      const sel = r.key === cur.selected, w = sel ? 0.45 : 0.16, lift = sel ? 0.12 : 0.07 + 0.01 * i, pos = [], side = [];
      const pts = xy.map((_, k) => { let x = 0, y = 0, n = 0; for (let q = Math.max(0, k - 3); q <= Math.min(xy.length - 1, k + 3); q++) { x += xy[q][0]; y += xy[q][1]; n++; } return [x / n, y / n]; });
      pts.forEach((p, k) => { const a = pts[Math.max(0, k - 1)], b = pts[Math.min(pts.length - 1, k + 1)], d = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1; side.push([-(b[1] - a[1]) / d * w, (b[0] - a[0]) / d * w]); });
      const v = (k, s) => { const x = pts[k][0] + side[k][0] * s, y = pts[k][1] + side[k][1] * s; return [x, y, groundZ(x, y) + lift]; };
      for (let k = 0; k + 1 < pts.length; k++) pos.push(...v(k, -1), ...v(k + 1, -1), ...v(k + 1, 1), ...v(k, -1), ...v(k + 1, 1), ...v(k, 1));
      const geo = new THREE.BufferGeometry(); geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
      routeGroup.add(new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: sel && r.key === "shade_3d" ? "#2fbf71" : r.color, side: THREE.DoubleSide, transparent: true, opacity: sel ? 0.95 : 0.7 })));
    });
  }
  function pins(a, b) {
    empty(pinGroup);
    for (const [p, color] of [[a, "#1d2b22"], [b, "#2fbf71"]]) {
      if (!p) continue; const [x, y] = p.xy, mat = new THREE.MeshBasicMaterial({ color });
      // an address sits in the middle of its house, so float that pin above the roof
      const z = Math.max(groundZ(x, y), ...mini.buildings.filter((_, i) => inBox(boxes[i], x, y)).map(o => o.z + o.ridge - 1.5));
      const head = new THREE.Mesh(new THREE.SphereGeometry(0.7, 18, 12), mat), tip = new THREE.Mesh(upright(new THREE.ConeGeometry(0.45, 2.2, 14)).rotateX(Math.PI), mat);
      head.position.set(x, y, z + 4.6); tip.position.set(x, y, z + 3.2); pinGroup.add(head, tip);
    }
  }

  // ---------- walking ----------
  const me = { x: S / 2, y: S / 2, z: 0, yaw: 0, pitch: -0.04 }, marker = hereMarker(); scene.add(marker);
  const boxes = [...mini.buildings, ...mini.cars].map(b => ({ x: b.x, y: b.y, c: Math.cos(b.angle), s: Math.sin(b.angle), l: b.length / 2 + BODY, w: b.width / 2 + BODY }));
  const posts = trees.map(t => ({ x: t.x, y: t.y, r: trunkR(t) + BODY }));
  const inBox = (o, x, y) => { const u = (x - o.x) * o.c + (y - o.y) * o.s, v = -(x - o.x) * o.s + (y - o.y) * o.c; return Math.abs(u) < o.l && Math.abs(v) < o.w ? [u, v] : null; };
  const free = (x, y) => x > 1 && y > 1 && x < S - 1 && y < S - 1 && !boxes.some(o => inBox(o, x, y)) && !posts.some(o => Math.hypot(x - o.x, y - o.y) < o.r - 1e-6);
  /** Is there nothing solid within r metres of here? Used to plan everybody's paths. */
  const gapTo = (o, x, y) => { const u = Math.abs((x - o.x) * o.c + (y - o.y) * o.s) - o.l + BODY, v = Math.abs(-(x - o.x) * o.s + (y - o.y) * o.c) - o.w + BODY; return Math.hypot(Math.max(u, 0), Math.max(v, 0)) + Math.min(Math.max(u, v), 0); };
  const still = [...boxes], clear = (x, y, r) => x > r && y > r && x < S - r && y < S - r && !still.some(o => Math.abs(x - o.x) < o.l + o.w + r && Math.abs(y - o.y) < o.l + o.w + r && gapTo(o, x, y) <= r) && !posts.some(t => Math.hypot(x - t.x, y - t.y) <= t.r - BODY + r);

  // ---------- scenery ----------
  const front = houses.userData.doors, garden = gardenPaths(picture, S, front, roadPts); tex.needsUpdate = true;
  const lampSpots = [];
  for (const f of meta.map) if (f.kind.startsWith("highway") && f.name && !/footway|path|cycleway|steps|pedestrian|service|track/.test(f.kind)) {
    const w = /tertiary|secondary|primary|trunk/.test(f.kind) ? 11 : 8; let side = 1;
    for (let i = 0; i + 1 < f.xy.length; i++) { const [a, b] = [f.xy[i], f.xy[i + 1]], d = Math.hypot(b[0] - a[0], b[1] - a[1]), nx = (b[1] - a[1]) / d, ny = -(b[0] - a[0]) / d;
      for (let t = 9; t < d - 7; t += 5) { const x = a[0] + (b[0] - a[0]) * t / d + nx * side * (w / 2 + 2.1), y = a[1] + (b[1] - a[1]) * t / d + ny * side * (w / 2 + 2.1); if (clear(x, y, 0.6) && !roadPts.some(q => q[3] && Math.hypot(q[0] - x, q[1] - y) < q[3] / 2 + 0.6) && lampSpots.every(q => Math.hypot(q[0] - x, q[1] - y) > 24)) { lampSpots.push([x, y, Math.atan2(-ny * side, -nx * side)]); side = -side; } } }
  }
  const lampLight = lamps(town, groundZ, lampSpots); for (const [x, y] of lampSpots) posts.push({ x, y, r: 0.12 + BODY });
  const beds = []; for (const b of mini.buildings) for (const [u, v, l, a] of [[0, 1, b.length, Math.PI / 2], [0, -1, b.length, -Math.PI / 2], [1, 0, b.width, 0], [-1, 0, b.width, Math.PI]]) for (let q = -l / 2 + 1; q < l / 2 - 0.8; q += 1.9) { const lx = u ? u * b.length / 2 : q, ly = v ? v * b.width / 2 : q, c = Math.cos(b.angle), s = Math.sin(b.angle); beds.push([b.x + lx * c - ly * s, b.y + lx * s + ly * c, b.angle + a]); }
  const flock = birds(scene, S), grown = plants(scene, S, groundZ, garden.isLawn, clear, beds.filter((_, i) => i % 3));

  function step(dx, dy) {                                // slide along walls instead of stopping dead
    let x = clamp(me.x + dx, 1.01, S - 1.01), y = clamp(me.y + dy, 1.01, S - 1.01);
    for (let pass = 0; pass < 3; pass++) {
      for (const o of boxes) {
        const h = inBox(o, x, y); if (!h) continue; let [u, v] = h;
        if (o.l - Math.abs(u) < o.w - Math.abs(v)) u = Math.sign(u) * (o.l + 0.001); else v = (Math.sign(v) || 1) * (o.w + 0.001);
        x = o.x + u * o.c - v * o.s; y = o.y + u * o.s + v * o.c;
      }
      for (const o of posts) { const d = Math.hypot(x - o.x, y - o.y); if (d < o.r) { x = o.x + (x - o.x) / (d || 1) * o.r; y = o.y + (y - o.y) / (d || 1) * o.r; } }
    }
    if (free(x, y)) { me.x = x; me.y = y; }
  }
  /** Stand at (x, y), or at the nearest free spot, optionally facing a point. */
  function standAt(x, y, face) {
    const roomy = (px, py) => [[0, 0], [1.6, 0], [-1.6, 0], [0, 1.6], [0, -1.6]].every(([a, b]) => free(px + a, py + b));
    search: for (const ok of [roomy, free]) for (let r = 0; r < 40; r += 0.5) for (let k = 0; k < (r ? 24 : 1); k++) {
      const px = x + r * Math.cos(k * 0.2618), py = y + r * Math.sin(k * 0.2618);
      if (ok(px, py)) { me.x = px; me.y = py; break search; }
    }
    if (face) me.yaw = Math.atan2(face[1] - me.y, face[0] - me.x);
    me.pitch = -0.04; me.z = groundZ(me.x, me.y); gather(); status();
  }
  function home() {                                      // the longest street, looking along it, unless there is a route
    if (path && path.length > 8) return standAt(...path[0], path[Math.min(path.length - 1, 24)]);
    let best = 0, seg = [[S / 2, S / 2], [S / 2 + 1, S / 2]];
    for (const f of meta.map) if (f.name && f.kind.startsWith("highway")) for (let i = 0; i + 1 < f.xy.length; i++) {
      const d = Math.hypot(f.xy[i + 1][0] - f.xy[i][0], f.xy[i + 1][1] - f.xy[i][1]); if (d > best) { best = d; seg = [f.xy[i], f.xy[i + 1]]; }
    }
    const at = (t) => seg[0].map((v, i) => clamp(v + (seg[1][i] - v) * t, 3, S - 3));
    standAt(...at(0.3), at(1));
  }

  // ---------- the family ----------
  // You lead. Everyone else walks in your footsteps, so nobody ends up inside a house.
  const people = FAMILY.map(makeCharacter); for (const p of people) scene.add(p.body, p.shade);
  let lead = people[0], together = true, eyes = false, speed = 9, back = 8, reach = 8, trail = [];
  const others = () => together ? people.filter(p => p !== lead) : [];
  function gather() {                                    // line up behind you, on free ground
    lead.x = me.x; lead.y = me.y; lead.heading = me.yaw; trail = [[me.x, me.y]];
    const c = Math.cos(me.yaw), s = Math.sin(me.yaw), taken = [[me.x, me.y]];
    for (const [n, p] of others().entries()) {
      const bx = me.x - c * (1.1 + n * 0.5) - s * (n % 2 ? 0.8 : -0.8), by = me.y - s * (1.1 + n * 0.5) + c * (n % 2 ? 0.8 : -0.8);
      find: for (let r = 0; r < 12; r += 0.4) for (let k = 0; k < (r ? 12 : 1); k++) {
        const x = bx + r * Math.cos(k * 0.5236), y = by + r * Math.sin(k * 0.5236);
        if (free(x, y) && taken.every(q => Math.hypot(q[0] - x, q[1] - y) > 0.75)) { p.x = x; p.y = y; taken.push([x, y]); break find; }
      }
      p.heading = me.yaw; p.path = null;
    }
  }
  /** The point `d` metres back along your footsteps, and the way they were heading. */
  function footprint(d) {
    for (let i = trail.length - 1; i > 0; i--) {
      const [ax, ay] = trail[i], [bx, by] = trail[i - 1], l = Math.hypot(ax - bx, ay - by);
      if (d <= l) return { x: ax + (bx - ax) * d / l, y: ay + (by - ay) * d / l, ux: (ax - bx) / l, uy: (ay - by) / l };
      d -= l;
    }
    return null;
  }
  function moveFamily(dt, moved) {
    const [lx, ly] = trail[trail.length - 1]; if (Math.hypot(me.x - lx, me.y - ly) > 0.3) { trail.push([me.x, me.y]); if (trail.length > 80) trail.shift(); }
    const stretch = 1 + Math.min(1, moved / Math.max(dt, 1e-3) / 20);          // spread out a little when running
    others().forEach((p, n) => {
      const f = footprint((1.1 + n * 0.55) * stretch); let d = 0;
      if (f) {
        const side = (n % 2 ? 1 : -1) * (n < 2 ? 0.95 : 0.6), wide = free(f.x - f.uy * side, f.y + f.ux * side), tx = f.x - (wide ? f.uy * side : 0), ty = f.y + (wide ? f.ux * side : 0);
        const gap = Math.hypot(tx - p.x, ty - p.y), go = Math.min(gap, Math.max(speed, gap * 3) * 1.15 * (keys.has("run") ? RUN : 1) * dt);
        if (gap > 0.08) { p.x += (tx - p.x) / gap * go; p.y += (ty - p.y) / gap * go; d = go; p.heading = turnTo(p.heading, Math.atan2(ty - p.y, tx - p.x), dt * 10); }
      }
      p.z = groundZ(p.x, p.y); p.pose(dt, d, sunDir);
    });
  }
  function choose(id) {
    const next = people.find(p => p.spec.id === id); if (!next || next === lead) return;
    // swap places, so the newly chosen one steps to the front
    const old = lead; [old.x, old.y, old.heading] = [next.x, next.y, next.heading]; if (!together) next.body.visible = true;
    lead = next; lead.x = me.x; lead.y = me.y; lead.heading = me.yaw; status();
  }
  function bring(on) { together = on; if (on) gather(); }
  /** How far the camera can sit behind you before it would be inside a house or a tree crown. */
  function room(cx, cy, cz, dx, dy, dz) {
    const near = mini.buildings.map((b, i) => [boxes[i], b.z + b.ridge]).filter(([o]) => Math.hypot(o.x - cx, o.y - cy) < o.l + o.w + back);
    const crowns = trees.filter(t => Math.hypot(t.x - cx, t.y - cy) < t.r + back);
    for (let d = 0.6; d <= back; d += 0.3) {
      const x = cx + dx * d, y = cy + dy * d, z = cz + dz * d;
      if (near.some(([o, top]) => z < top && inBox(o, x, y)) || crowns.some(t => { const g0 = groundZ(t.x, t.y); return z > g0 + t.base - 0.3 && z < g0 + t.height && Math.hypot(x - t.x, y - t.y) < t.r * 0.95; })) return Math.max(0.9, d - 0.5);
    }
    return back;
  }

  // ---------- the neighbours ----------
  const life = makeNeighbours({ scene, size: S, roads: meta.map, groundZ, doors: houses.userData.doors, hedges: mini.hedges, carGeometry: car, paintCar: shiny(), carColours: CARS, clear });
  boxes.push(...life.cars.map(c => c.box));              // you bump into moving cars too

  let active = false, above = false, started = false; const keys = new Set();
  const MOVE = { KeyW: 1, KeyA: 1, KeyS: 1, KeyD: 1, KeyQ: 1, KeyE: 1, ArrowUp: 1, ArrowDown: 1, ArrowLeft: 1, ArrowRight: 1 };
  addEventListener("keydown", (e) => {
    if (!active || e.ctrlKey || e.metaKey || e.altKey) return;
    const el = e.target, field = el.matches?.("input, textarea, select");
    if (field && (el.type !== "range" || e.code.startsWith("Arrow"))) return;   // typing, or nudging a slider
    if (e.code === "KeyV" && !e.repeat) return lookFromAbove(!above);
    if (e.code === "KeyC" && !e.repeat) { if (above) lookFromAbove(false); else eyes = !eyes; return status(); }
    if (e.code.startsWith("Shift")) keys.add("run");
    if (!MOVE[e.code]) return;
    e.preventDefault(); if (above) lookFromAbove(false); keys.add(e.code);
  });
  addEventListener("keyup", (e) => { keys.delete(e.code); if (e.code.startsWith("Shift")) keys.delete("run"); });
  addEventListener("blur", () => keys.clear());
  const ray = new THREE.Raycaster(), dom = renderer.domElement; let drag = null; dom.style.touchAction = "none";
  dom.addEventListener("pointerdown", (e) => { document.activeElement?.blur?.(); drag = { x: e.clientX, y: e.clientY, far: 0 }; dom.setPointerCapture(e.pointerId); });
  dom.addEventListener("pointermove", (e) => {
    if (!drag) return; const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY; drag.far += Math.abs(dx) + Math.abs(dy);
    if (!above) { me.yaw += dx * 0.0042; me.pitch = clamp(me.pitch + dy * 0.0035, -1.2, 1.2); }
  });
  dom.addEventListener("wheel", (e) => { if (above) return; e.preventDefault(); back = clamp(back * Math.exp(e.deltaY * 0.001), 2.5, 16); }, { passive: false });
  dom.addEventListener("pointercancel", () => { drag = null; });
  dom.addEventListener("pointerup", (e) => {
    const click = drag && drag.far < 5; drag = null; if (!click || !(above || isPicking())) return;
    const q = dom.getBoundingClientRect();
    ray.setFromCamera(new THREE.Vector2((e.clientX - q.left) / q.width * 2 - 1, 1 - (e.clientY - q.top) / q.height * 2), camera);
    const hit = ray.intersectObject(landMesh)[0]; if (!hit) return;
    if (isPicking()) onPick([hit.point.x, hit.point.y]); else standAt(hit.point.x, hit.point.y);
  });

  function lookFromAbove(on) {
    above = on; orbit.enabled = on; keys.clear();
    if (on) {
      const fx = Math.cos(me.yaw), fy = Math.sin(me.yaw);
      orbit.target.set(me.x, me.y, me.z); camera.position.set(me.x - fx * 75, me.y - fy * 75, me.z + 62);
    }
    scene.fog.near = on ? 300 : 90; scene.fog.far = on ? 1100 : 420; resize(); status();
  }
  function resize() {
    const w = view.clientWidth, h = view.clientHeight; if (!w || !h) return;
    renderer.setSize(w, h); camera.aspect = w / h; camera.fov = above ? 45 : 62; camera.near = above ? 2 : 0.1;
    // the panel covers the left side, so aim at the middle of what is left
    camera.setViewOffset(w, h, innerWidth > 820 ? -238 : 0, innerWidth > 820 ? 0 : h * 0.28, w, h);
  }
  addEventListener("resize", () => { if (active) resize(); });

  /** Light at a point of the miniature itself: 0 to 1, a few rays toward the sun from head height. */
  const probe = new THREE.Raycaster(); probe.far = 400;
  function modelSun(x, y, z = groundZ(x, y) + 1.5) {
    if (!now || now.elevation <= 0) return 0;
    probe.set(new THREE.Vector3(x, y, z), sunDir); return probe.intersectObject(town, true).length ? 0 : 1;
  }
  let last = "";
  function status() {
    let street = "", d = 14; for (const [x, y, name] of roadPts) { const q = Math.hypot(x - me.x, y - me.y); if (name && q < d) { d = q; street = name; } }
    const face = (Math.atan2(Math.cos(me.yaw) * E[0] + Math.sin(me.yaw) * E[1], Math.cos(me.yaw) * N[0] + Math.sin(me.yaw) * N[1]) * 180 / Math.PI + 360) % 360;
    const light = !now || now.elevation <= 0 ? "down" : modelSun(me.x, me.y, me.z + 1.2) ? "sun" : "shade";
    const s = { street, light, facing: ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][Math.round(face / 45) % 8], above, eyes, who: lead.spec.id }, key = JSON.stringify(s);
    if (key !== last) { last = key; onStatus(s); }
  }
  let t0 = 0, checkAt = 0, turnOf = 0, slow = 0, seen = 0;
  /** Too slow for this computer? Draw fewer pixels until it is smooth. */
  function keepSmooth(ms) {
    if (ms > 400) return;                                // the tab was hidden or the town was still loading
    slow += ms; if (++seen < 45) return;
    const mean = slow / seen; slow = seen = 0;
    if (mean > 26 && sharp > 0.6) { sharp = Math.max(0.6, sharp * 0.8); renderer.setPixelRatio(sharp); resize(); }
    else if (mean > 34) grown.lawn.visible = false;     // still slow: do without the blades of grass
  }
  function frame(t) {
    if (!active) return;
    requestAnimationFrame(frame);
    keepSmooth(t - t0);
    const dt = clamp((t - t0) / 1000 || 0, 0.001, 0.25); t0 = t;       // real time, so a slow computer does not mean slow walking
    const x0 = me.x, y0 = me.y;
    if (!above) {
      const on = (...k) => k.some(q => keys.has(q)) ? 1 : 0;
      me.yaw += (on("ArrowLeft", "KeyQ") - on("ArrowRight", "KeyE")) * 2.1 * dt;
      const f = on("KeyW", "ArrowUp") - on("KeyS", "ArrowDown"), s = on("KeyD") - on("KeyA"), n = Math.hypot(f, s);
      if (n) {
        const v = speed * (keys.has("run") ? RUN : 1) * dt / n, c = Math.cos(me.yaw), q = Math.sin(me.yaw), parts = Math.ceil(v * n / 0.3);
        for (let k = 0; k < parts; k++) step((f * c + s * q) * v / parts, (f * q - s * c) * v / parts);
        lead.heading = turnTo(lead.heading, me.yaw - Math.atan2(s, f), dt * 12);
      }
    }
    const moved = Math.hypot(me.x - x0, me.y - y0);
    me.z += (groundZ(me.x, me.y) - me.z) * Math.min(1, dt * 12);
    lead.x = me.x; lead.y = me.y; lead.z = me.z;
    for (const p of people) p.body.visible = p === lead ? above || !eyes : together;
    lead.pose(dt, moved, sunDir, above ? 2.4 : 1); moveFamily(dt, moved);
    for (const p of people) if (!p.body.visible) p.shade.visible = false;
    U.time.value = t / 1000; flock(t / 1000, !now || now.elevation > 1); life.update(dt, { me: lead, family: others(), sun: sunDir, above });
    if (above) orbit.update();
    else {
      const tall = lead.spec.h, cp = Math.cos(me.pitch), dx = Math.cos(me.yaw) * cp, dy = Math.sin(me.yaw) * cp, dz = Math.sin(me.pitch);
      if (eyes) { camera.position.set(me.x, me.y, me.z + tall * 0.94); camera.lookAt(me.x + dx, me.y + dy, me.z + tall * 0.94 + dz); }
      else {                                             // over the shoulder, a little above
        const cz = me.z + Math.max(tall, 1.1) + 0.25, up = 0.4 - dz, l = Math.hypot(dx, dy, up), want = room(me.x, me.y, cz, -dx / l, -dy / l, up / l);
        reach = want < reach ? want : reach + (want - reach) * Math.min(1, dt * 4);
        const px = me.x - dx / l * reach, py = me.y - dy / l * reach;
        camera.position.set(px, py, Math.max(cz + up / l * reach, groundZ(clamp(px, 0, S), clamp(py, 0, S)) + 0.5)); camera.lookAt(me.x + dx * 1.5, me.y + dy * 1.5, cz - 0.3 + dz);
      }
    }
    marker.visible = above; marker.position.set(me.x, me.y, me.z + lead.spec.h * 2.4 + 2.6 + Math.sin(t / 300) * 0.4); marker.rotation.z = t / 900;
    air.mesh.position.copy(camera.position); ball.position.copy(camera.position).addScaledVector(sunDir, 700);
    if (t > checkAt) {                                   // one character per turn: is this one standing in the sun?
      checkAt = t + 40; const all = [lead, ...others(), ...life.inView(me, above)], p = all[turnOf++ % all.length];
      p.sunny = modelSun(p.x, p.y, groundZ(p.x, p.y) + (p.spec ? 0.8 * p.spec.h : 1.7)) > 0;
      if (turnOf % 4 === 0) status();
    }
    renderer.render(scene, camera);
  }
  function setActive(on) {
    if (on === active) return; active = on; keys.clear();
    if (on) { if (!started) { started = true; home(); } resize(); last = ""; status(); requestAnimationFrame((t) => { t0 = t; frame(t); }); }
  }
  return { setActive, resize, paint, routes, pins, home, standAt, lookFromAbove, modelSun, me, counts: mini.counts, family: FAMILY, faces: portraits(), choose, bring, setSpeed(v) { speed = v; }, people, life, clear, grown, get lead() { return lead.spec.id; }, get eyes() { return eyes; }, get sharp() { return sharp; }, get above() { return above; }, info: renderer.info, get sunDir() { return sunDir; } };
}
