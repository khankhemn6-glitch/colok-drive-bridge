/*
 * Smoke test 3D science scenes (2 distinct scenes: Space & Underwater)
 * Verifies Three.js + kit_3d.js + Playwright WebGL SwiftShader pipeline.
 */
window.buildScene = function (sceneIdx, THREE, kit, scene, camera, sceneData) {
  if (sceneIdx === 0) {
    kit.setupLighting(scene, "space");

    const planet = kit.createScienceProp("planet", { radius: 2.3, color: 0x3b82f6, ringColor: 0xfbbf24 });
    planet.position.set(0.6, 2.2, -3.5);
    scene.add(planet);

    const rocket = kit.createScienceProp("rocket", { color: 0xf8fafc });
    rocket.position.set(-1.6, 1.4, 0.2);
    rocket.rotation.z = -0.35;
    scene.add(rocket);

    const astro = kit.createCharacter({
      bodyColor: 0xe2e8f0,
      accessory: "astronaut_helmet",
      scale: 0.95,
    });
    astro.group.position.set(1.2, -0.4, 2.2);
    scene.add(astro.group);

    // Floating asteroid rocks for depth
    const rocks = [];
    for (let i = 0; i < 6; i++) {
      const rock = kit.createScienceProp("rock", { radius: 0.35 + (i % 3) * 0.15, color: 0x94a3b8 });
      rock.position.set((i - 2.5) * 1.4, 0.3 + (i % 2) * 2.1, -1.5 - (i % 3) * 1.2);
      scene.add(rock);
      rocks.push(rock);
    }

    camera.position.set(0, 1.5, 9.5);
    camera.lookAt(0, 1.2, 0);
    return { planet, rocket, astro, rocks };
  }

  // Scene 1: Underwater trench + submarine + diver + animated water surface
  kit.setupLighting(scene, "underwater");

  const seabed = kit.createGround(0x1f4e5f, 80, true);
  seabed.position.y = -2.0;
  scene.add(seabed);

  const water = kit.createWater(60, 60, 5.2, 0x1e90ff);
  scene.add(water);

  const sub = kit.createScienceProp("submarine", { color: 0xf59e0b });
  sub.position.set(-0.6, 1.6, 0.0);
  scene.add(sub);

  const diver = kit.createCharacter({
    bodyColor: 0x0ea5e9,
    pantsColor: 0x1e293b,
    accessory: "diver_mask",
    scale: 0.85,
  });
  diver.group.position.set(1.8, -0.6, 2.1);
  scene.add(diver.group);

  const rockL = kit.createScienceProp("rock", { radius: 1.3, color: 0x334155 });
  rockL.position.set(-3.2, -2.0, -2.5);
  scene.add(rockL);

  const rockR = kit.createScienceProp("rock", { radius: 1.1, color: 0x475569 });
  rockR.position.set(2.8, -2.0, -3.2);
  scene.add(rockR);

  camera.position.set(0, 1.2, 9.8);
  camera.lookAt(0, 0.8, 0);
  return { water, sub, diver };
};

window.updateScene = function (sceneIdx, t, duration, THREE, kit, scene, camera, sceneData, state) {
  const prog = Math.min(1, Math.max(0, t / Math.max(0.001, duration)));

  if (sceneIdx === 0) {
    state.planet.rotation.y = t * 0.35;
    state.rocket.position.y = 1.4 + Math.sin(t * 1.8) * 0.35;
    state.rocket.rotation.z = -0.35 + Math.sin(t * 1.2) * 0.08;
    state.astro.group.position.y = -0.4 + Math.sin(t * 1.5) * 0.3;
    state.astro.animateFloat(t);
    for (let i = 0; i < state.rocks.length; i++) {
      state.rocks[i].rotation.y = t * (0.4 + i * 0.08);
      state.rocks[i].rotation.x = t * 0.25;
    }
    camera.position.set(Math.sin(prog * 1.2) * 1.4, 1.6 + Math.cos(prog * 1.0) * 0.35, 9.5 - prog * 1.2);
    camera.lookAt(0.2, 1.2, -0.5);
    return;
  }

  state.water.userData.update(t);
  state.sub.position.x = -0.8 + Math.sin(t * 0.7) * 0.85;
  state.sub.position.y = 1.6 + Math.sin(t * 1.5) * 0.22;
  const prop = state.sub.getObjectByName("propeller");
  if (prop) prop.rotation.x = t * 14.0;
  state.diver.animateFloat(t);
  state.diver.group.position.y = -0.6 + Math.cos(t * 1.6) * 0.25;
  camera.position.set(Math.cos(prog * 1.1) * 1.2, 1.1 + Math.sin(prog * 1.2) * 0.25, 9.6 - prog * 1.1);
  camera.lookAt(0, 0.8, 0);
};
