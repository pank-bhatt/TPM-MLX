/**
 * Interactive 3D Gaussian Splat (.spz / .ply) WebGL viewer powered by Three.js + SparkJS.
 * Mirrors Apple ml-flito's coordinate alignment (LiTo Z-up -> Three.js Y-up: rotation.x = -PI/2).
 *
 * Designed to share Apple Silicon GPUs safely with MLX:
 * - Inline viewers render on-demand (no idle 60 fps spin).
 * - Off-screen cards pause automatically via IntersectionObserver.
 * - Background tabs pause automatically via visibilitychange.
 * - Heavy MLX generation pauses all inline viewers via pauseAllSplatViewers().
 * - Fullscreen lightbox viewers may pass { autoRotate: true, ignoreGlobalPause: true }.
 */

const activeViewers = new WeakMap();
const liveViewers = new Set();
let pauseDepth = 0;
let visibilityListenerAttached = false;
let threeDepsPromise = null;

function ensureVisibilityListener() {
    if (visibilityListenerAttached || typeof document === "undefined") return;
    visibilityListenerAttached = true;
    document.addEventListener("visibilitychange", () => {
        for (const state of Array.from(liveViewers)) {
            if (document.hidden) {
                if (state.rafId) {
                    cancelAnimationFrame(state.rafId);
                    state.rafId = 0;
                }
            } else {
                state.needsRender = true;
                scheduleFrame(state);
            }
        }
    });
}

function shouldRender(state) {
    if (!state || state.disposed) return false;
    if (!state.container || !state.container.isConnected) return false;
    if (typeof document !== "undefined" && document.hidden) return false;
    if (!state.isVisible) return false;
    if (pauseDepth > 0 && !state.ignoreGlobalPause) return false;
    return state.autoRotate || state.interacting || state.settleFrames > 0 || state.needsRender;
}

function scheduleFrame(state) {
    if (!shouldRender(state) || state.rafId) return;
    state.rafId = requestAnimationFrame(() => renderTick(state));
}

function renderTick(state) {
    state.rafId = 0;
    if (state.disposed) return;
    if (!state.container || !state.container.isConnected) {
        disposeSplatViewer(state.container);
        return;
    }
    if (!shouldRender(state)) return;

    state.controls.update();
    state.renderer.render(state.scene, state.camera);
    state.needsRender = false;
    if (state.settleFrames > 0) state.settleFrames -= 1;

    if (state.autoRotate || state.interacting || state.settleFrames > 0) {
        scheduleFrame(state);
    }
}

export function pauseAllSplatViewers() {
    pauseDepth += 1;
    for (const state of Array.from(liveViewers)) {
        if (!state.ignoreGlobalPause && state.rafId) {
            cancelAnimationFrame(state.rafId);
            state.rafId = 0;
        }
    }
}

export function resumeAllSplatViewers() {
    pauseDepth = Math.max(0, pauseDepth - 1);
    if (pauseDepth === 0) {
        for (const state of Array.from(liveViewers)) {
            if (!state.disposed) {
                state.needsRender = true;
                scheduleFrame(state);
            }
        }
    }
}

export function disposeAllSplatViewers() {
    for (const state of Array.from(liveViewers)) {
        disposeSplatViewer(state.container);
    }
}

async function loadThreeDeps() {
    if (!threeDepsPromise) {
        threeDepsPromise = Promise.all([
            import("three"),
            import("three/addons/controls/OrbitControls.js"),
            import("@sparkjsdev/spark"),
        ]).then(([THREE, { OrbitControls }, { SparkRenderer, SplatMesh }]) => ({
            THREE,
            OrbitControls,
            SparkRenderer,
            SplatMesh,
        }));
    }
    return threeDepsPromise;
}

export function disposeSplatViewer(container) {
    if (!container) return;
    const state = activeViewers.get(container);
    if (!state) return;
    state.disposed = true;
    activeViewers.delete(container);
    liveViewers.delete(state);
    try {
        if (state.rafId) cancelAnimationFrame(state.rafId);
        if (state.resizeObserver) state.resizeObserver.disconnect();
        if (state.intersectionObserver) state.intersectionObserver.disconnect();
        if (state.controls) state.controls.dispose();
        if (state.splatMesh && typeof state.splatMesh.dispose === "function") {
            state.splatMesh.dispose();
        }
        if (state.renderer) {
            state.renderer.dispose();
            if (typeof state.renderer.forceContextLoss === "function") {
                try { state.renderer.forceContextLoss(); } catch (_) {}
            }
            if (state.renderer.domElement && state.renderer.domElement.parentNode === container) {
                container.removeChild(state.renderer.domElement);
            }
        }
    } catch (err) {
        console.debug("disposeSplatViewer cleanup note:", err);
    }
}

export async function mountSplatViewer(container, splatUrl, options = {}) {
    if (!container || !splatUrl) return;
    ensureVisibilityListener();
    disposeSplatViewer(container);

    const statusEl = document.createElement("div");
    statusEl.style.cssText = "position:absolute;inset:0;display:flex;align-items:center;justify-content:center;color:var(--text-secondary,#94a3b8);font-size:12px;pointer-events:none;";
    statusEl.textContent = "Loading 3D Gaussians…";
    container.style.position = "relative";
    container.innerHTML = "";
    container.appendChild(statusEl);

    try {
        const { THREE, OrbitControls, SparkRenderer, SplatMesh } = await loadThreeDeps();
        if (!container.isConnected) return;

        const width = Math.max(100, container.clientWidth || 480);
        const height = Math.max(100, container.clientHeight || 320);

        const scene = new THREE.Scene();
        const camera = new THREE.PerspectiveCamera(42, width / height, 0.05, 100);
        camera.position.set(0, 0.65, 2.35);

        const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
        renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
        renderer.setSize(width, height);
        renderer.setClearColor(0x000000, 0);
        container.appendChild(renderer.domElement);

        const spark = new SparkRenderer({ renderer });
        scene.add(spark);

        const controls = new OrbitControls(camera, renderer.domElement);
        controls.enableDamping = true;
        controls.dampingFactor = 0.07;
        // On-demand by default: only auto-rotate when explicitly requested (e.g. Fullscreen 3D)
        controls.autoRotate = options.autoRotate === true;
        controls.autoRotateSpeed = 1.6;
        controls.target.set(0, 0, 0);

        const splatMesh = new SplatMesh({ url: splatUrl });
        // Align LiTo Z-up frame to Three.js Y-up frame (matches Apple ml-flito demo)
        splatMesh.rotation.x = -Math.PI / 2;
        scene.add(splatMesh);

        const state = {
            container,
            scene,
            camera,
            renderer,
            controls,
            splatMesh,
            rafId: 0,
            resizeObserver: null,
            intersectionObserver: null,
            disposed: false,
            isVisible: true,
            settleFrames: 24,
            interacting: false,
            needsRender: true,
            autoRotate: options.autoRotate === true,
            ignoreGlobalPause: options.ignoreGlobalPause === true,
        };

        controls.addEventListener("start", () => {
            state.interacting = true;
            state.needsRender = true;
            scheduleFrame(state);
        });
        controls.addEventListener("change", () => {
            state.needsRender = true;
            scheduleFrame(state);
        });
        controls.addEventListener("end", () => {
            state.interacting = false;
            state.settleFrames = Math.max(state.settleFrames, 20);
            state.needsRender = true;
            scheduleFrame(state);
        });

        if (splatMesh.initialized && typeof splatMesh.initialized.then === "function") {
            splatMesh.initialized
                .then(() => {
                    if (statusEl.parentNode === container) container.removeChild(statusEl);
                    if (!state.disposed) {
                        state.settleFrames = Math.max(state.settleFrames, 18);
                        state.needsRender = true;
                        scheduleFrame(state);
                    }
                })
                .catch(() => {
                    statusEl.textContent = "Gaussian viewer load failed (try GLB or download PLY).";
                });
        } else if (statusEl.parentNode === container) {
            container.removeChild(statusEl);
        }

        if (typeof IntersectionObserver !== "undefined") {
            state.intersectionObserver = new IntersectionObserver((entries) => {
                for (const entry of entries) {
                    if (entry.target !== container) continue;
                    const vis = entry.isIntersecting;
                    state.isVisible = vis;
                    if (!vis && state.rafId) {
                        cancelAnimationFrame(state.rafId);
                        state.rafId = 0;
                    } else if (vis && !state.disposed) {
                        state.needsRender = true;
                        scheduleFrame(state);
                    }
                }
            }, { threshold: 0.01 });
            state.intersectionObserver.observe(container);
        }

        if (typeof ResizeObserver !== "undefined") {
            state.resizeObserver = new ResizeObserver((entries) => {
                for (const entry of entries) {
                    const nw = Math.max(100, entry.contentRect.width);
                    const nh = Math.max(100, entry.contentRect.height);
                    camera.aspect = nw / nh;
                    camera.updateProjectionMatrix();
                    renderer.setSize(nw, nh);
                    state.settleFrames = Math.max(state.settleFrames, 4);
                    state.needsRender = true;
                    scheduleFrame(state);
                }
            });
            state.resizeObserver.observe(container);
        }

        activeViewers.set(container, state);
        liveViewers.add(state);
        scheduleFrame(state);
    } catch (err) {
        statusEl.textContent = `3DGS viewer unavailable (${err.message}). Use 3D Mesh (GLB) or download PLY.`;
    }
}
