/**
 * Web Worker — 使用 onnxruntime-web 在浏览器端运行 DINOv3 ViT-S/16 注意力提取
 * 优先 WebGPU，自动回退 WASM，支持 Cache API 持久化缓存与流式下载进度。
 */

const ORT_VERSION = '1.31.1';
const ORT_CDN_BASES = [
    `https://cdn.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`,
    `https://fastly.jsdelivr.net/npm/onnxruntime-web@${ORT_VERSION}/dist/`,
    `https://unpkg.com/onnxruntime-web@${ORT_VERSION}/dist/`,
];
const MODEL_CACHE_NAME = 'vit-attention-onnx-v1';

let ort = null;
let session = null;
let activeProvider = '';
let initPromise = null;

function postProgress(stage, text, percent = null) {
    self.postMessage({ type: 'progress', stage, text, percent });
}

async function loadOrtRuntime() {
    if (ort) return ort;
    let lastErr = null;
    for (const base of ORT_CDN_BASES) {
        try {
            const mod = await import(`${base}ort.webgpu.bundle.min.mjs`);
            const runtime = mod.default || mod;
            runtime.env.wasm.wasmPaths = base;
            // GitHub Pages 默认无 COOP/COEP 隔离，单线程 WASM 最稳定
            runtime.env.wasm.numThreads = self.crossOriginIsolated
                ? Math.min(self.navigator?.hardwareConcurrency || 4, 4)
                : 1;
            runtime.env.wasm.simd = true;
            runtime.env.wasm.proxy = false;
            ort = runtime;
            return ort;
        } catch (err) {
            lastErr = err;
            console.warn(`[onnx-worker] CDN failed (${base}):`, err);
        }
    }
    throw new Error(`无法加载 onnxruntime-web 运行时: ${lastErr?.message || lastErr}`);
}

async function fetchModelWithCache(modelUrl) {
    // 1. 尝试读取 Cache API 本地缓存
    if (typeof caches !== 'undefined') {
        try {
            const cache = await caches.open(MODEL_CACHE_NAME);
            const cached = await cache.match(modelUrl);
            if (cached) {
                postProgress('download', '已从浏览器本地缓存加载模型权重', 100);
                return new Uint8Array(await cached.arrayBuffer());
            }
        } catch (err) {
            console.warn('[onnx-worker] Cache read skipped:', err);
        }
    }

    // 2. 流式下载并回报进度
    postProgress('download', '正在下载 DINOv3 ONNX 模型权重...', 0);
    const response = await fetch(modelUrl);
    if (!response.ok) {
        throw new Error(`模型下载失败 (HTTP ${response.status}): ${modelUrl}`);
    }

    const total = Number(response.headers.get('content-length') || 0);
    let bytes;

    if (response.body && total > 0) {
        const reader = response.body.getReader();
        const chunks = [];
        let received = 0;
        let lastReport = 0;

        while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            chunks.push(value);
            received += value.byteLength;

            const now = performance.now();
            if (now - lastReport > 80 || received >= total) {
                lastReport = now;
                const pct = Math.min(100, Math.round((received / total) * 100));
                const mbDone = (received / (1024 * 1024)).toFixed(1);
                const mbTotal = (total / (1024 * 1024)).toFixed(1);
                postProgress('download', `正在下载模型权重 ${mbDone} / ${mbTotal} MB (${pct}%)`, pct);
            }
        }

        bytes = new Uint8Array(received);
        let offset = 0;
        for (const chunk of chunks) {
            bytes.set(chunk, offset);
            offset += chunk.byteLength;
        }
    } else {
        bytes = new Uint8Array(await response.arrayBuffer());
        postProgress('download', '模型下载完成', 100);
    }

    // 3. 写入 Cache API 供后续秒开
    if (typeof caches !== 'undefined') {
        try {
            const cache = await caches.open(MODEL_CACHE_NAME);
            await cache.put(
                modelUrl,
                new Response(bytes, {
                    headers: {
                        'Content-Type': 'application/octet-stream',
                        'Content-Length': String(bytes.byteLength),
                    },
                })
            );
        } catch (err) {
            console.warn('[onnx-worker] Cache write skipped:', err);
        }
    }

    return bytes;
}

async function hasWebGPUAdapter() {
    if (!self.navigator || !self.navigator.gpu) return false;
    try {
        const adapter = await self.navigator.gpu.requestAdapter();
        return Boolean(adapter);
    } catch {
        return false;
    }
}

async function ensureSession(modelUrl) {
    if (session) return session;
    if (initPromise) return initPromise;

    initPromise = (async () => {
        postProgress('runtime', '正在加载 ONNX Runtime Web 引擎...', null);
        const runtime = await loadOrtRuntime();
        const modelBytes = await fetchModelWithCache(modelUrl);

        const canUseWebGPU = await hasWebGPUAdapter();
        if (canUseWebGPU) {
            try {
                postProgress('init', '正在初始化 WebGPU 推理引擎...', null);
                session = await runtime.InferenceSession.create(modelBytes, {
                    executionProviders: ['webgpu'],
                    graphOptimizationLevel: 'all',
                });
                activeProvider = 'WebGPU';
                return session;
            } catch (err) {
                console.warn('[onnx-worker] WebGPU 初始化失败，回退到 WASM:', err);
            }
        }

        postProgress('init', '正在初始化 WASM (CPU) 推理引擎...', null);
        session = await runtime.InferenceSession.create(modelBytes, {
            executionProviders: ['wasm'],
            graphOptimizationLevel: 'all',
        });
        activeProvider = 'WASM';
        return session;
    })();

    try {
        return await initPromise;
    } catch (err) {
        initPromise = null;
        throw err;
    }
}

/**
 * 执行推理并将 [1, L, H, gh, gw] 归一化为打包的 Uint8Array (L * H * gh * gw)
 */
async function runInference({ modelUrl, buffer, imgSize }) {
    const sess = await ensureSession(modelUrl);

    postProgress('infer', `正在计算自注意力 (${activeProvider})...`, null);
    const t0 = performance.now();

    const floatData = new Float32Array(buffer);
    const inputTensor = new ort.Tensor('float32', floatData, [1, 3, imgSize, imgSize]);

    let outputs;
    try {
        outputs = await sess.run({ pixel_values: inputTensor });
    } finally {
        if (typeof inputTensor.dispose === 'function') inputTensor.dispose();
    }

    const outTensor = outputs.attentions || Object.values(outputs)[0];
    const dims = outTensor.dims; // [1, layers, heads, gridH, gridW]
    const [, layers, heads, gridH, gridW] = dims;

    let rawData;
    try {
        rawData = typeof outTensor.getData === 'function'
            ? await outTensor.getData()
            : outTensor.data;
    } finally {
        if (typeof outTensor.dispose === 'function') outTensor.dispose();
    }

    const mapSize = gridH * gridW;
    const totalMaps = layers * heads;
    const packed = new Uint8Array(totalMaps * mapSize);

    // 逐 (layer, head) min-max 归一化至 [0, 255]，与 model.py 一致
    for (let idx = 0; idx < totalMaps; idx++) {
        const base = idx * mapSize;
        let lo = Infinity;
        let hi = -Infinity;
        for (let i = 0; i < mapSize; i++) {
            const v = rawData[base + i];
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        const invRange = 255 / (hi - lo + 1e-8);
        for (let i = 0; i < mapSize; i++) {
            const q = (rawData[base + i] - lo) * invRange;
            packed[base + i] = q < 0 ? 0 : q > 255 ? 255 : q | 0;
        }
    }

    const elapsedMs = Math.round(performance.now() - t0);
    return {
        packed,
        layers,
        heads,
        gridH,
        gridW,
        provider: activeProvider,
        elapsedMs,
    };
}

self.onmessage = async (event) => {
    const { id, type, payload } = event.data;
    try {
        if (type === 'infer') {
            const result = await runInference(payload);
            self.postMessage(
                {
                    id,
                    type: 'result',
                    payload: {
                        buffer: result.packed.buffer,
                        layers: result.layers,
                        heads: result.heads,
                        gridH: result.gridH,
                        gridW: result.gridW,
                        provider: result.provider,
                        elapsedMs: result.elapsedMs,
                    },
                },
                [result.packed.buffer]
            );
        }
    } catch (err) {
        self.postMessage({
            id,
            type: 'error',
            error: err?.message || String(err),
        });
    }
};
