/*
 * kit_3d.js — 3D Toon / Cel-Shaded asset library for Colok Story (Three.js r149)
 * Offline-safe global: window.kit
 */
(function (global) {
  "use strict";

  const THREE = global.THREE;
  if (!THREE) {
    throw new Error("THREE global not found. Ensure vendor/three.min.js is loaded first.");
  }

  let _sharedGradientTex = null;
  let _sharedOutlineMat = null;

  function _getGradientMap() {
    if (_sharedGradientTex) return _sharedGradientTex;
    // 3-band crisp cel-shading ramp using RGBAFormat (WebGL2 & SwiftShader safe)
    const data = new Uint8Array([
      92, 92, 92, 255,
      178, 178, 178, 255,
      255, 255, 255, 255,
    ]);
    const tex = new THREE.DataTexture(data, 3, 1, THREE.RGBAFormat);
    tex.minFilter = THREE.NearestFilter;
    tex.magFilter = THREE.NearestFilter;
    tex.generateMipmaps = false;
    tex.needsUpdate = true;
    _sharedGradientTex = tex;
    return tex;
  }

  function _getOutlineMat(hexColor) {
    if (!hexColor && _sharedOutlineMat) return _sharedOutlineMat;
    const mat = new THREE.MeshBasicMaterial({
      color: hexColor || 0x141414,
      side: THREE.BackSide,
    });
    if (!hexColor) _sharedOutlineMat = mat;
    return mat;
  }

  function toonMat(hexColor, opts) {
    const o = opts || {};
    const params = {
      color: hexColor !== undefined ? hexColor : 0xffffff,
      gradientMap: _getGradientMap(),
    };
    if (o.transparent) {
      params.transparent = true;
      params.opacity = o.opacity !== undefined ? o.opacity : 0.75;
    }
    if (o.emissive !== undefined) {
      params.emissive = new THREE.Color(o.emissive);
      params.emissiveIntensity = o.emissiveIntensity !== undefined ? o.emissiveIntensity : 0.4;
    }
    if (o.side !== undefined) params.side = o.side;
    return new THREE.MeshToonMaterial(params);
  }

  function makeOutlinedMesh(geometry, hexColor, outlineWidth, matOpts) {
    const width = outlineWidth !== undefined ? outlineWidth : 0.035;
    const group = new THREE.Group();
    const main = new THREE.Mesh(geometry, toonMat(hexColor, matOpts));
    main.castShadow = true;
    main.receiveShadow = true;
    group.add(main);

    if (width > 0) {
      const outlineMesh = new THREE.Mesh(geometry, _getOutlineMat(0x141414));
      outlineMesh.scale.setScalar(1 + width);
      outlineMesh.castShadow = false;
      outlineMesh.receiveShadow = false;
      outlineMesh.userData.isOutline = true;
      group.add(outlineMesh);
    }
    group.userData.mainMesh = main;
    Object.defineProperty(group, "material", {
      get: function () { return main.material; },
      enumerable: false,
      configurable: true,
    });
    return group;
  }

  function _disposeObject(obj) {
    if (obj.geometry && obj.geometry.dispose) {
      obj.geometry.dispose();
    }
    if (obj.material) {
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const m of mats) {
        if (!m || m === _sharedOutlineMat) continue;
        if (m.map && m.map !== _sharedGradientTex && m.map.dispose) m.map.dispose();
        if (m.gradientMap && m.gradientMap !== _sharedGradientTex && m.gradientMap.dispose) {
          m.gradientMap.dispose();
        }
        if (m.dispose) m.dispose();
      }
    }
  }

  function clearScene(scene) {
    if (!scene) return;
    const toRemove = scene.children.slice();
    for (const child of toRemove) {
      child.traverse(_disposeObject);
      scene.remove(child);
    }
    scene.fog = null;
  }

  function setupLighting(scene, preset) {
    const p = String(preset || "daylight").toLowerCase();
    let bg = 0x87ceeb;
    let fog = null;
    let hemiSky = 0xffffff;
    let hemiGround = 0x557755;
    let hemiInt = 0.85;
    let dirColor = 0xfff8e7;
    let dirInt = 1.25;
    let dirPos = [12, 20, 14];

    if (p === "space") {
      bg = 0x090d1f;
      hemiSky = 0x6b88ff;
      hemiGround = 0x16192b;
      hemiInt = 0.65;
      dirColor = 0xffffff;
      dirInt = 1.45;
      dirPos = [18, 16, 18];
      fog = new THREE.FogExp2(0x090d1f, 0.012);
    } else if (p === "underwater") {
      bg = 0x0b486b;
      hemiSky = 0x45c4d6;
      hemiGround = 0x062336;
      hemiInt = 0.9;
      dirColor = 0xb8f2ff;
      dirInt = 1.1;
      dirPos = [4, 22, 8];
      fog = new THREE.FogExp2(0x0b486b, 0.032);
    } else if (p === "lab") {
      bg = 0xe8eff5;
      hemiSky = 0xffffff;
      hemiGround = 0x9aa8b8;
      hemiInt = 1.05;
      dirColor = 0xffffff;
      dirInt = 1.1;
      dirPos = [10, 18, 12];
      fog = new THREE.FogExp2(0xe8eff5, 0.012);
    } else if (p === "dramatic") {
      bg = 0x1f1422;
      hemiSky = 0xff8a65;
      hemiGround = 0x1b1126;
      hemiInt = 0.6;
      dirColor = 0xffd180;
      dirInt = 1.65;
      dirPos = [-14, 18, 10];
      fog = new THREE.FogExp2(0x1f1422, 0.02);
    } else {
      // daylight
      bg = 0x7ec8f2;
      hemiSky = 0xfffef5;
      hemiGround = 0x5c8a52;
      hemiInt = 0.9;
      dirColor = 0xfff6dc;
      dirInt = 1.3;
      dirPos = [12, 22, 14];
      fog = new THREE.FogExp2(0x9dd8f8, 0.008);
    }

    scene.background = new THREE.Color(bg);
    scene.fog = fog;

    const hemi = new THREE.HemisphereLight(hemiSky, hemiGround, hemiInt);
    scene.add(hemi);

    const dir = new THREE.DirectionalLight(dirColor, dirInt);
    dir.position.set(dirPos[0], dirPos[1], dirPos[2]);
    dir.castShadow = true;
    dir.shadow.mapSize.set(1024, 1024);
    dir.shadow.camera.near = 1;
    dir.shadow.camera.far = 80;
    const d = 18;
    dir.shadow.camera.left = -d;
    dir.shadow.camera.right = d;
    dir.shadow.camera.top = d;
    dir.shadow.camera.bottom = -d;
    dir.shadow.bias = -0.0005;
    scene.add(dir);

    // Subtle rim light for strong silhouette pop on toon shading
    const rim = new THREE.DirectionalLight(0xaad8ff, 0.45);
    rim.position.set(-12, 8, -14);
    scene.add(rim);

    return {
      hemi,
      dir,
      rim,
      sun: dir,
      key: dir,
      keyLight: dir,
      directional: dir,
      ambient: hemi,
    };
  }

  function createGround(hexColor, size, showGrid) {
    const s = size !== undefined ? size : 80;
    const group = new THREE.Group();
    const geo = new THREE.PlaneGeometry(s, s);
    const mat = toonMat(hexColor !== undefined ? hexColor : 0x5ea358);
    const plane = new THREE.Mesh(geo, mat);
    plane.rotation.x = -Math.PI / 2;
    plane.receiveShadow = true;
    group.add(plane);

    if (showGrid !== false) {
      const grid = new THREE.GridHelper(s, Math.min(40, Math.round(s / 2)), 0x1e2a2f, 0x3b4d54);
      grid.position.y = 0.01;
      grid.material.transparent = true;
      grid.material.opacity = 0.18;
      group.add(grid);
    }
    return group;
  }

  function createWater(width, depth, y, color) {
    const w = width !== undefined ? width : 60;
    const d = depth !== undefined ? depth : 60;
    const geo = new THREE.PlaneGeometry(w, d, 24, 24);
    geo.rotateX(-Math.PI / 2);
    const baseY = new Float32Array(geo.attributes.position.count);
    for (let i = 0; i < geo.attributes.position.count; i++) {
      baseY[i] = geo.attributes.position.getY(i);
    }
    const mat = toonMat(color !== undefined ? color : 0x1e90ff, {
      transparent: true,
      opacity: 0.62,
      side: THREE.DoubleSide,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.y = y !== undefined ? y : 0;
    mesh.receiveShadow = true;
    mesh.userData.update = function (t) {
      const pos = geo.attributes.position;
      for (let i = 0; i < pos.count; i++) {
        const vx = pos.getX(i);
        const vz = pos.getZ(i);
        const wave = Math.sin(vx * 0.35 + t * 2.2) * 0.18 + Math.cos(vz * 0.3 + t * 1.7) * 0.14;
        pos.setY(i, baseY[i] + wave);
      }
      pos.needsUpdate = true;
      geo.computeVertexNormals();
    };
    mesh.update = mesh.userData.update;
    return mesh;
  }

  function createCharacter(opts) {
    const o = opts || {};
    const skinColor = o.skinColor !== undefined ? o.skinColor : 0xffd5b5;
    const bodyColor = o.bodyColor !== undefined ? o.bodyColor : 0x2f80ed;
    const pantsColor = o.pantsColor !== undefined ? o.pantsColor : 0x2c3e50;
    const accessory = o.accessory || "";
    const scale = o.scale !== undefined ? o.scale : 1.0;

    const group = new THREE.Group();

    // Torso (capsule)
    const torsoColor = accessory === "lab_coat" ? 0xf7f9fc : accessory === "astronaut_helmet" ? 0xecf0f1 : bodyColor;
    const torso = makeOutlinedMesh(new THREE.CapsuleGeometry(0.42, 0.72, 6, 14), torsoColor, 0.055);
    torso.position.y = 1.52;
    group.add(torso);

    // Optional lab coat tie / badge
    if (accessory === "lab_coat") {
      const tie = makeOutlinedMesh(new THREE.BoxGeometry(0.14, 0.45, 0.08), bodyColor, 0.04);
      tie.position.set(0, 0.12, 0.40);
      torso.add(tie);
    }
    if (accessory === "astronaut_helmet") {
      const chestBox = makeOutlinedMesh(new THREE.BoxGeometry(0.44, 0.32, 0.14), 0xdbe4ec, 0.04);
      chestBox.position.set(0, 0.15, 0.41);
      torso.add(chestBox);
    }

    // Head (round)
    const head = makeOutlinedMesh(new THREE.SphereGeometry(0.46, 18, 16), skinColor, 0.05);
    head.position.y = 2.48;
    group.add(head);

    // Eyes (2 crisp black dots)
    const eyeGeo = new THREE.SphereGeometry(0.055, 10, 10);
    const eyeMat = new THREE.MeshBasicMaterial({ color: 0x111111 });
    const eyeL = new THREE.Mesh(eyeGeo, eyeMat);
    eyeL.position.set(-0.15, 0.05, 0.41);
    const eyeR = new THREE.Mesh(eyeGeo, eyeMat);
    eyeR.position.set(0.15, 0.05, 0.41);
    head.add(eyeL, eyeR);

    // Expressive smile / mouth
    const mouth = new THREE.Mesh(
      new THREE.TorusGeometry(0.09, 0.022, 8, 14, Math.PI),
      new THREE.MeshBasicMaterial({ color: 0x222222 })
    );
    mouth.position.set(0, -0.09, 0.415);
    mouth.rotation.z = Math.PI;
    head.add(mouth);

    // Accessories
    if (accessory === "astronaut_helmet") {
      const visor = new THREE.Mesh(
        new THREE.SphereGeometry(0.56, 18, 16),
        toonMat(0x8ae8ff, { transparent: true, opacity: 0.38 })
      );
      head.add(visor);
      const collar = makeOutlinedMesh(new THREE.TorusGeometry(0.42, 0.075, 10, 20), 0xf39c12, 0.04);
      collar.rotation.x = Math.PI / 2;
      collar.position.y = -0.38;
      head.add(collar);
    } else if (accessory === "diver_mask") {
      const frame = makeOutlinedMesh(new THREE.BoxGeometry(0.56, 0.24, 0.14), 0xf59e0b, 0.04);
      frame.position.set(0, 0.06, 0.42);
      head.add(frame);
      const glass = new THREE.Mesh(
        new THREE.BoxGeometry(0.46, 0.16, 0.06),
        toonMat(0x7ce8ff, { transparent: true, opacity: 0.65 })
      );
      glass.position.set(0, 0.06, 0.47);
      head.add(glass);
    } else if (accessory === "glasses") {
      const gMat = new THREE.MeshBasicMaterial({ color: 0x1a1a1a });
      const rimL = new THREE.Mesh(new THREE.TorusGeometry(0.11, 0.02, 8, 16), gMat);
      rimL.position.set(-0.15, 0.05, 0.44);
      const rimR = new THREE.Mesh(new THREE.TorusGeometry(0.11, 0.02, 8, 16), gMat);
      rimR.position.set(0.15, 0.05, 0.44);
      const bridge = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.02, 0.02), gMat);
      bridge.position.set(0, 0.05, 0.44);
      head.add(rimL, rimR, bridge);
    } else if (accessory === "hat") {
      const brim = makeOutlinedMesh(new THREE.CylinderGeometry(0.62, 0.62, 0.06, 18), 0x3b2f2f, 0.04);
      brim.position.y = 0.34;
      const crown = makeOutlinedMesh(new THREE.CylinderGeometry(0.32, 0.38, 0.32, 16), 0x5c4033, 0.045);
      crown.position.y = 0.52;
      head.add(brim, crown);
    }

    // Arms (tubular outlined)
    const armGeo = new THREE.CapsuleGeometry(0.12, 0.54, 4, 10);
    const leftArm = new THREE.Group();
    leftArm.position.set(-0.56, 1.88, 0);
    const leftArmMesh = makeOutlinedMesh(armGeo, torsoColor, 0.06);
    leftArmMesh.position.y = -0.32;
    leftArm.add(leftArmMesh);
    group.add(leftArm);

    const rightArm = new THREE.Group();
    rightArm.position.set(0.56, 1.88, 0);
    const rightArmMesh = makeOutlinedMesh(armGeo, torsoColor, 0.06);
    rightArmMesh.position.y = -0.32;
    rightArm.add(rightArmMesh);
    group.add(rightArm);

    // Legs
    const legGeo = new THREE.CapsuleGeometry(0.14, 0.62, 4, 10);
    const leftLeg = new THREE.Group();
    leftLeg.position.set(-0.21, 0.96, 0);
    const leftLegMesh = makeOutlinedMesh(legGeo, pantsColor, 0.06);
    leftLegMesh.position.y = -0.38;
    leftLeg.add(leftLegMesh);
    group.add(leftLeg);

    const rightLeg = new THREE.Group();
    rightLeg.position.set(0.21, 0.96, 0);
    const rightLegMesh = makeOutlinedMesh(legGeo, pantsColor, 0.06);
    rightLegMesh.position.y = -0.38;
    rightLeg.add(rightLegMesh);
    group.add(rightLeg);

    group.scale.setScalar(scale);

    // Expose rig properties & animators directly on THREE.Group so BOTH
    // `char.position.set(...)` / `scene.add(char)` AND `char.group.position.set(...)` / `scene.add(char.group)` work!
    group.group = group;
    group.head = head;
    group.torso = torso;
    group.leftArm = leftArm;
    group.rightArm = rightArm;
    group.leftLeg = leftLeg;
    group.rightLeg = rightLeg;
    group.animateIdle = function (t) {
      torso.position.y = 1.52 + Math.sin(t * 2.4) * 0.04;
      head.position.y = 2.48 + Math.sin(t * 2.4 - 0.3) * 0.045;
      head.rotation.z = Math.sin(t * 1.3) * 0.05;
      leftArm.rotation.z = 0.14 + Math.sin(t * 2.2) * 0.06;
      rightArm.rotation.z = -0.14 - Math.sin(t * 2.2) * 0.06;
    };
    group.animateWalk = function (t) {
      const s = Math.sin(t * 6.0);
      leftLeg.rotation.x = s * 0.55;
      rightLeg.rotation.x = -s * 0.55;
      leftArm.rotation.x = -s * 0.45;
      rightArm.rotation.x = s * 0.45;
      torso.position.y = 1.52 + Math.abs(Math.cos(t * 6.0)) * 0.08;
      head.position.y = 2.48 + Math.abs(Math.cos(t * 6.0)) * 0.08;
    };
    group.animateFloat = function (t) {
      torso.rotation.z = Math.sin(t * 1.4) * 0.08;
      leftArm.rotation.z = 0.65 + Math.sin(t * 1.8) * 0.22;
      rightArm.rotation.z = -0.65 - Math.cos(t * 1.6) * 0.22;
      leftLeg.rotation.x = Math.sin(t * 1.5) * 0.28;
      rightLeg.rotation.x = -Math.sin(t * 1.5) * 0.28;
      head.rotation.y = Math.sin(t * 0.9) * 0.2;
    };
    return group;
  }

  function createScienceProp(type, opts) {
    const o = opts || {};
    const t = String(type || "rock").toLowerCase();
    const g = new THREE.Group();

    if (t === "planet") {
      const r = o.radius || 1.8;
      const body = makeOutlinedMesh(new THREE.SphereGeometry(r, 24, 20), o.color || 0x3b82f6, 0.03);
      g.add(body);
      if (o.rings !== false) {
        const ring = makeOutlinedMesh(new THREE.TorusGeometry(r * 1.55, r * 0.14, 8, 36), o.ringColor || 0xfbbf24, 0.025);
        ring.scale.y = 0.25;
        ring.rotation.x = Math.PI * 0.42;
        g.add(ring);
      }
    } else if (t === "atom") {
      const nuc = makeOutlinedMesh(new THREE.SphereGeometry(0.45, 16, 14), o.color || 0xef4444, 0.05);
      g.add(nuc);
      for (let i = 0; i < 3; i++) {
        const pivot = new THREE.Group();
        pivot.rotation.set(i * 0.85, i * 1.05, 0);
        const orbit = new THREE.Mesh(
          new THREE.TorusGeometry(1.4, 0.045, 8, 36),
          toonMat(0x22d3ee)
        );
        pivot.add(orbit);
        const electron = makeOutlinedMesh(new THREE.SphereGeometry(0.18, 12, 12), 0xffe852, 0.05);
        electron.position.set(1.4, 0, 0);
        pivot.add(electron);
        g.add(pivot);
      }
    } else if (t === "submarine") {
      const hull = makeOutlinedMesh(new THREE.CapsuleGeometry(0.75, 2.2, 8, 18), o.color || 0xf59e0b, 0.04);
      hull.rotation.z = Math.PI / 2;
      g.add(hull);
      const tower = makeOutlinedMesh(new THREE.BoxGeometry(0.95, 0.72, 0.65), o.color || 0xf59e0b, 0.045);
      tower.position.set(-0.2, 0.85, 0);
      g.add(tower);
      const periscope = makeOutlinedMesh(new THREE.CylinderGeometry(0.06, 0.06, 0.6, 10), 0x334155, 0.05);
      periscope.position.set(-0.1, 1.4, 0);
      g.add(periscope);
      const win = makeOutlinedMesh(new THREE.SphereGeometry(0.32, 14, 12), 0x38bdf8, 0.04);
      win.position.set(0.9, 0.05, 0.56);
      win.scale.z = 0.4;
      g.add(win);
      const win2 = win.clone();
      win2.position.z = -0.56;
      g.add(win2);
      const prop = makeOutlinedMesh(new THREE.BoxGeometry(0.12, 0.95, 0.24), 0x334155, 0.05);
      prop.position.set(-1.95, 0, 0);
      prop.name = "propeller";
      g.add(prop);
    } else if (t === "rocket") {
      const body = makeOutlinedMesh(new THREE.CylinderGeometry(0.48, 0.54, 2.2, 18), o.color || 0xf1f5f9, 0.045);
      g.add(body);
      const nose = makeOutlinedMesh(new THREE.ConeGeometry(0.48, 0.95, 18), 0xef4444, 0.045);
      nose.position.y = 1.56;
      g.add(nose);
      const win = makeOutlinedMesh(new THREE.SphereGeometry(0.22, 14, 12), 0x38bdf8, 0.04);
      win.position.set(0, 0.35, 0.45);
      win.scale.z = 0.45;
      g.add(win);
      for (let i = 0; i < 3; i++) {
        const fin = makeOutlinedMesh(new THREE.BoxGeometry(0.12, 0.72, 0.52), 0xef4444, 0.04);
        const a = (i / 3) * Math.PI * 2;
        fin.position.set(Math.sin(a) * 0.56, -0.78, Math.cos(a) * 0.56);
        fin.rotation.y = a;
        g.add(fin);
      }
      const flame = makeOutlinedMesh(new THREE.ConeGeometry(0.36, 0.9, 14), 0xffa502, 0.0, { emissive: 0xff6b00, emissiveIntensity: 0.75 });
      flame.rotation.x = Math.PI;
      flame.position.y = -1.5;
      flame.name = "flame";
      g.add(flame);
    } else if (t === "blood_cell") {
      const cell = makeOutlinedMesh(new THREE.TorusGeometry(0.65, 0.28, 12, 24), o.color || 0xdc2626, 0.04);
      cell.rotation.x = Math.PI / 2;
      g.add(cell);
      const center = makeOutlinedMesh(new THREE.CylinderGeometry(0.55, 0.55, 0.16, 18), 0x991b1b, 0.03);
      g.add(center);
    } else if (t === "bacteria") {
      const body = makeOutlinedMesh(new THREE.CapsuleGeometry(0.4, 1.1, 8, 16), o.color || 0x22c55e, 0.05);
      g.add(body);
      for (let i = 0; i < 8; i++) {
        const spike = makeOutlinedMesh(new THREE.ConeGeometry(0.08, 0.35, 8), 0x86efac, 0.03);
        const a = (i / 8) * Math.PI * 2;
        spike.position.set(Math.cos(a) * 0.48, ((i % 3) - 1) * 0.35, Math.sin(a) * 0.48);
        spike.rotation.z = -Math.cos(a) * 1.4;
        g.add(spike);
      }
    } else if (t === "beaker") {
      const glass = new THREE.Mesh(
        new THREE.CylinderGeometry(0.55, 0.62, 1.4, 18),
        toonMat(0xdbeafe, { transparent: true, opacity: 0.48 })
      );
      g.add(glass);
      const liquid = makeOutlinedMesh(new THREE.CylinderGeometry(0.5, 0.55, 0.8, 16), o.color || 0x06b6d4, 0.03);
      liquid.position.y = -0.25;
      g.add(liquid);
      const rim = makeOutlinedMesh(new THREE.TorusGeometry(0.56, 0.05, 8, 22), 0x94a3b8, 0.03);
      rim.rotation.x = Math.PI / 2;
      rim.position.y = 0.7;
      g.add(rim);
    } else if (t === "mountain") {
      const peak = makeOutlinedMesh(new THREE.ConeGeometry(o.radius || 2.8, o.height || 4.8, 7), o.color || 0x64748b, 0.025);
      peak.position.y = (o.height || 4.8) / 2;
      g.add(peak);
      if (o.snow !== false) {
        const cap = makeOutlinedMesh(new THREE.ConeGeometry((o.radius || 2.8) * 0.38, (o.height || 4.8) * 0.36, 7), 0xf8fafc, 0.02);
        cap.position.y = (o.height || 4.8) * 0.82;
        g.add(cap);
      }
    } else if (t === "tree") {
      const trunk = makeOutlinedMesh(new THREE.CylinderGeometry(0.2, 0.28, 1.3, 10), 0x8b5a2b, 0.045);
      trunk.position.y = 0.65;
      g.add(trunk);
      const crown = makeOutlinedMesh(new THREE.DodecahedronGeometry(0.95, 0), o.color || 0x22c55e, 0.04);
      crown.position.y = 1.9;
      g.add(crown);
    } else if (t === "building") {
      const h = o.height || 3.6;
      const w = o.width || 1.8;
      const block = makeOutlinedMesh(new THREE.BoxGeometry(w, h, w), o.color || 0xcbd5e1, 0.03);
      block.position.y = h / 2;
      g.add(block);
      const winMat = toonMat(0x38bdf8);
      for (let row = 0; row < 3; row++) {
        for (let col = -1; col <= 1; col += 2) {
          const wp = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.42, 0.06), winMat);
          wp.position.set(col * 0.42, 0.9 + row * 0.95, w / 2 + 0.01);
          g.add(wp);
        }
      }
    } else {
      // rock
      const rock = makeOutlinedMesh(new THREE.DodecahedronGeometry(o.radius || 0.85, 0), o.color || 0x71717a, 0.04);
      rock.scale.set(1.2, 0.8, 1.0);
      rock.position.y = (o.radius || 0.85) * 0.5;
      g.add(rock);
    }

    if (o.scale) g.scale.setScalar(o.scale);
    return g;
  }

  global.kit = {
    toonMat,
    makeOutlinedMesh,
    clearScene,
    setupLighting,
    createGround,
    createWater,
    createCharacter,
    createScienceProp,
  };
})(window);
