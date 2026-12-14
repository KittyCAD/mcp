import {
  AmbientLight,
  Box3,
  DirectionalLight,
  LoadingManager,
  PerspectiveCamera,
  Scene,
  Sphere,
  Vector3,
  WebGLRenderer,
} from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

function disposeModel(root) {
  const textures = new Set(),
    materials = new Set(),
    geometries = new Set();
  root?.traverse((object) => {
    if (object.geometry) geometries.add(object.geometry);
    for (const material of [].concat(object.material ?? [])) {
      materials.add(material);
      for (const value of Object.values(material))
        if (value?.isTexture) textures.add(value);
    }
  });
  for (const item of [...geometries, ...materials, ...textures]) item.dispose();
}

export function createScene(canvas) {
  const renderer = new WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  const scene = new Scene();
  const camera = new PerspectiveCamera(36, 1, 0.01, 1000);
  const controls = new OrbitControls(camera, canvas);
  controls.listenToKeyEvents(canvas);
  const draw = () => renderer.render(scene, camera);
  controls.addEventListener("change", draw);
  const light = new DirectionalLight(0xffffff, 2.6);
  light.position.set(3, 5, 4);
  scene.add(light, new AmbientLight(0xffffff, 1.8));
  const manager = new LoadingManager();
  manager.setURLModifier((url) => {
    if (!/^(blob:|data:image\/)/.test(url))
      throw Error("The preview requires embedded geometry and textures.");
    return url;
  });
  const loader = new GLTFLoader(manager);
  let model,
    generation = 0;
  const sphere = new Sphere();
  function resize() {
    const { width, height } = canvas.getBoundingClientRect();
    if (!width || !height) return;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    draw();
  }
  const observer = new ResizeObserver(resize);
  observer.observe(canvas);
  function fit() {
    if (!model) return;
    resize();
    const halfFov = (camera.fov * Math.PI) / 360;
    const fov = Math.min(halfFov, Math.atan(Math.tan(halfFov) * camera.aspect));
    const radius = Math.max(1e-6, sphere.radius);
    const distance = (1.12 * radius) / Math.sin(fov);
    camera.near = radius / 1000;
    camera.far = distance * 100;
    controls.minDistance = radius / 50;
    controls.maxDistance = distance * 20;
    controls.target.copy(sphere.center);
    camera.position
      .copy(sphere.center)
      .addScaledVector(new Vector3(1, 0.8, 1).normalize(), distance);
    camera.updateProjectionMatrix();
    controls.update();
    draw();
  }
  function clear() {
    generation++;
    if (model) {
      scene.remove(model);
      disposeModel(model);
      model = null;
    }
    draw();
  }
  return {
    fit,
    clear,
    async load(data) {
      clear();
      const ticket = generation;
      const bytes = Uint8Array.from(atob(data), (ch) => ch.charCodeAt(0));
      const gltf = await loader.parseAsync(bytes.buffer, "");
      if (ticket !== generation) {
        disposeModel(gltf.scene);
        return;
      }
      model = gltf.scene;
      const box = new Box3().setFromObject(model);
      if (box.isEmpty()) {
        clear();
        throw Error("The export contains no visible geometry.");
      }
      box.getBoundingSphere(sphere);
      scene.add(model);
      fit();
    },
    zoom(factor) {
      const offset = camera.position.clone().sub(controls.target);
      camera.position
        .copy(controls.target)
        .add(
          offset.setLength(
            Math.min(
              controls.maxDistance,
              Math.max(controls.minDistance, offset.length() * factor),
            ),
          ),
        );
      controls.update();
      draw();
    },
    orbit(angle) {
      camera.position
        .sub(controls.target)
        .applyAxisAngle(camera.up, angle)
        .add(controls.target);
      controls.update();
      draw();
    },
    dispose() {
      clear();
      observer.disconnect();
      controls.dispose();
      renderer.dispose();
    },
  };
}
