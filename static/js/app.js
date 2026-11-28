/**
 * 主交互模块 — 支持双模式运行：
 *   - 'api'  : 本地 FastAPI + PyTorch 后端 (/api/analyze)
 *   - 'onnx' : 纯浏览器端 onnxruntime-web (WebGPU / WASM) 推理，可直接部署于 GitHub Pages
 */
import { AttentionScene } from './scene.js';

const BACKEND_MODE = window.__VIT_BACKEND__ || 'onnx';
const MODEL_URL = window.__VIT_MODEL_URL__ || './static/models/dinov3_vits16_attn.onnx';
const DEFAULT_IMAGE_URL = window.__VIT_DEFAULT_IMAGE__ || (BACKEND_MODE === 'api' ? '/api/default-image' : './default.jpg');
const ONNX_IMAGE_SIZE = 512;
const OUTPUT_SIZE = 256;

/* ═══════════ Viridis 色图 ═══════════ */
const VIRIDIS_STOPS = [
    [68, 1, 84], [72, 35, 116], [64, 67, 135], [52, 94, 141],
    [41, 120, 142], [32, 144, 140], [34, 167, 132], [68, 190, 112],
    [121, 209, 81], [189, 222, 38], [253, 231, 37],
];

const viridisLUT = new Uint8Array(256 * 3);
{
    const n = VIRIDIS_STOPS.length - 1;
    for (let i = 0; i < 256; i++) {
        const t = (i / 255) * n;
        const lo = Math.floor(t);
        const hi = Math.min(lo + 1, n);
        const f = t - lo;
        for (let c = 0; c < 3; c++) {
            viridisLUT[i * 3 + c] = Math.round(
                VIRIDIS_STOPS[lo][c] * (1 - f) + VIRIDIS_STOPS[hi][c] * f
            );
        }
    }
}

/* ═══════════ 全局状态 ═══════════ */
let scene = null;
let rawAttentions = [];     // { layer, head, img: HTMLImageElement | HTMLCanvasElement }
let originalImg = null;     // HTMLImageElement
let colorMode = 'heatmap';
let overlayOpacity = 1.0;
let layerFilter = -1;
let headFilter = -1;
let isAnalyzing = false;

/* ═══════════ 加载提示辅助 ═══════════ */

function setLoadingState(visible, message = '正在分析注意力模式', percent = null) {
    const overlay = document.getElementById('loadingOverlay');
    const textEl = document.getElementById('loadingMessage');
    const progressWrap = document.getElementById('loadingProgress');
    const progressBar = document.getElementById('loadingProgressBar');

    if (overlay) overlay.hidden = !visible;
    if (textEl && message) textEl.textContent = message;
    if (progressWrap && progressBar) {
        if (typeof percent === 'number' && Number.isFinite(percent)) {
            progressWrap.hidden = false;
            progressBar.style.width = `${Math.max(0, Math.min(100, percent))}%`;
        } else {
            progressWrap.hidden = true;
        }
    }
}

function setEngineBadge(label) {
    const badge = document.getElementById('engineBadge');
    if (badge && label) {
        badge.textContent = label;
        badge.hidden = false;
    }
}

/* ═══════════ 工具函数 ═══════════ */

function loadImageFromBase64(b64) {
    return new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = reject;
        img.src = 'data:image/png;base64,' + b64;
    });
}

function loadImageFromFile(file) {
    return new Promise((resolve, reject) => {
        const url = URL.createObjectURL(file);
        const img = new Image();
        img.onload = () => {
            URL.revokeObjectURL(url);
            resolve(img);
        };
        img.onerror = (err) => {
            URL.revokeObjectURL(url);
            reject(err);
        };
        img.src = url;
    });
}

/** 将上传图像缩放为 512x512 并转换为 [1, 3, H, W] float32 ([0, 1]) NCHW 缓冲 */
function imageToNCHWFloat32(img, size) {
    const cv = document.createElement('canvas');
    cv.width = size;
    cv.height = size;
    const ctx = cv.getContext('2d', { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(img, 0, 0, size, size);

    const { data } = ctx.getImageData(0, 0, size, size);
    const hw = size * size;
    const tensor = new Float32Array(3 * hw);
    const inv255 = 1 / 255;

    for (let i = 0; i < hw; i++) {
        const p = i * 4;
        tensor[i] = data[p] * inv255;
        tensor[hw + i] = data[p + 1] * inv255;
        tensor[2 * hw + i] = data[p + 2] * inv255;
    }
    return tensor;
}

/** 将单张 gridH×gridW 灰度注意力图以 nearest-neighbor 上采样为 OUTPUT_SIZE×OUTPUT_SIZE canvas */
function attentionMapToCanvas(packed, offset, gridH, gridW, outSize) {
    const smallCv = document.createElement('canvas');
    smallCv.width = gridW;
    smallCv.height = gridH;
    const smallCtx = smallCv.getContext('2d');
    const imgData = smallCtx.createImageData(gridW, gridH);
    const dst = imgData.data;

    const total = gridH * gridW;
    for (let i = 0; i < total; i++) {
        const v = packed[offset + i];
        const p = i * 4;
        dst[p] = v;
        dst[p + 1] = v;
        dst[p + 2] = v;
        dst[p + 3] = 255;
    }
    smallCtx.putImageData(imgData, 0, 0);

    const outCv = document.createElement('canvas');
    outCv.width = outSize;
    outCv.height = outSize;
    const outCtx = outCv.getContext('2d');
    outCtx.imageSmoothingEnabled = false;
    outCtx.drawImage(smallCv, 0, 0, outSize, outSize);
    return outCv;
}

/** 将原图缩放为正方形 256×256 HTMLCanvasElement（与 API 端 thumb 一致，用于热力图叠加与 3D 展示） */
function makeSquareImage(img, size) {
    return new Promise((resolve) => {
        const cv = document.createElement('canvas');
        cv.width = size;
        cv.height = size;
        const ctx = cv.getContext('2d');
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = 'high';
        ctx.drawImage(img, 0, 0, size, size);

        const out = new Image();
        out.onload = () => resolve(out);
        out.src = cv.toDataURL('image/png');
    });
}

/** 根据当前模式/透明度生成单张纹理 canvas */
function generateTexture(attnImg, origImg, mode, opacity) {
    const S = attnImg.width;
    const cv = document.createElement('canvas');
    cv.width = S; cv.height = S;
    const ctx = cv.getContext('2d');

    if (mode === 'heatmap' && origImg) {
        ctx.drawImage(origImg, 0, 0, S, S);
        const origData = ctx.getImageData(0, 0, S, S);
        const px = origData.data;

        const attnCv = document.createElement('canvas');
        attnCv.width = S; attnCv.height = S;
        const attnCtx = attnCv.getContext('2d');
        attnCtx.drawImage(attnImg, 0, 0, S, S);
        const attnPx = attnCtx.getImageData(0, 0, S, S).data;

        const a = opacity;
        for (let i = 0, len = S * S; i < len; i++) {
            const v = attnPx[i * 4];
            const ri = v * 3;
            px[i * 4]     = Math.round(px[i * 4]     * (1 - a) + viridisLUT[ri]     * a);
            px[i * 4 + 1] = Math.round(px[i * 4 + 1] * (1 - a) + viridisLUT[ri + 1] * a);
            px[i * 4 + 2] = Math.round(px[i * 4 + 2] * (1 - a) + viridisLUT[ri + 2] * a);
        }
        ctx.putImageData(origData, 0, 0);
    } else {
        ctx.drawImage(attnImg, 0, 0, S, S);
    }
    return cv;
}

/** 生成全部 72 张纹理并交给场景 */
function buildPlanes() {
    if (!rawAttentions.length || !scene) return;
    const items = rawAttentions.map(a => ({
        layer: a.layer,
        head: a.head,
        canvas: generateTexture(a.img, originalImg, colorMode, overlayOpacity),
    }));
    scene.setPlanes(items);
    scene.setFilter(layerFilter, headFilter);
}

/** 仅更新纹理 (模式/透明度切换时) */
function refreshTextures() {
    if (!rawAttentions.length || !scene || !scene.planes.length) return;
    const cvs = rawAttentions.map(a =>
        generateTexture(a.img, originalImg, colorMode, overlayOpacity)
    );
    scene.updateTextures(cvs);
}

/* ═══════════ ONNX Web Worker 客户端 ═══════════ */

let onnxWorker = null;
let workerReqId = 0;
const workerPending = new Map();

function getOnnxWorker() {
    if (!onnxWorker) {
        const workerUrl = new URL('./onnx-worker.js', import.meta.url);
        onnxWorker = new Worker(workerUrl, { type: 'module' });
        onnxWorker.onmessage = (event) => {
            const msg = event.data;
            if (msg.type === 'progress') {
                setLoadingState(true, msg.text, msg.percent);
                return;
            }
            const pending = workerPending.get(msg.id);
            if (!pending) return;
            workerPending.delete(msg.id);
            if (msg.type === 'result') {
                pending.resolve(msg.payload);
            } else {
                pending.reject(new Error(msg.error || 'ONNX 推理失败'));
            }
        };
        onnxWorker.onerror = (err) => {
            const message = err?.message || 'ONNX Worker 异常终止';
            for (const pending of workerPending.values()) {
                pending.reject(new Error(message));
            }
            workerPending.clear();
            onnxWorker = null;
        };
    }
    return onnxWorker;
}

function inferViaOnnx(tensorFloat32, imgSize) {
    return new Promise((resolve, reject) => {
        const id = ++workerReqId;
        workerPending.set(id, { resolve, reject });
        const resolvedModelUrl = new URL(MODEL_URL, window.location.href).href;
        getOnnxWorker().postMessage(
            {
                id,
                type: 'infer',
                payload: {
                    modelUrl: resolvedModelUrl,
                    buffer: tensorFloat32.buffer,
                    imgSize,
                },
            },
            [tensorFloat32.buffer]
        );
    });
}

/* ═══════════ 上传与推理（双模式分发） ═══════════ */

async function analyzeWithApi(file) {
    setLoadingState(true, '正在通过后端分析注意力模式', null);
    const form = new FormData();
    form.append('file', file);

    const res = await fetch('/api/analyze', { method: 'POST', body: form });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();

    const tasks = data.attentions.map(async (a) => ({
        layer: a.layer,
        head: a.head,
        img: await loadImageFromBase64(a.image),
    }));
    rawAttentions = await Promise.all(tasks);
    originalImg = await loadImageFromBase64(data.original_image);
    setEngineBadge('PyTorch API');
}

async function analyzeWithOnnx(file) {
    setLoadingState(true, '正在预处理图像...', null);
    const loadedImg = await loadImageFromFile(file);
    const tensor = imageToNCHWFloat32(loadedImg, ONNX_IMAGE_SIZE);

    const result = await inferViaOnnx(tensor, ONNX_IMAGE_SIZE);
    const packed = new Uint8Array(result.buffer);
    const { layers, heads, gridH, gridW, provider, elapsedMs } = result;
    const mapSize = gridH * gridW;

    setLoadingState(true, '正在渲染 72 张注意力热力图...', null);
    const items = [];
    let idx = 0;
    for (let layer = 0; layer < layers; layer++) {
        for (let head = 0; head < heads; head++) {
            items.push({
                layer,
                head,
                img: attentionMapToCanvas(packed, idx * mapSize, gridH, gridW, OUTPUT_SIZE),
            });
            idx++;
        }
    }

    rawAttentions = items;
    originalImg = await makeSquareImage(loadedImg, OUTPUT_SIZE);
    setEngineBadge(`ONNX · ${provider} (${elapsedMs}ms)`);
}

async function handleFile(file) {
    if (!file || !file.type.startsWith('image/') || isAnalyzing) return;
    isAnalyzing = true;

    const hint = document.getElementById('sceneHint');
    if (hint) hint.hidden = true;
    setLoadingState(true, '正在准备分析...', null);

    try {
        if (BACKEND_MODE === 'api') {
            await analyzeWithApi(file);
        } else {
            await analyzeWithOnnx(file);
        }

        // 场景内放置原图
        scene.setImage(originalImg);
        buildPlanes();
    } catch (err) {
        console.error('Analysis failed:', err);
        alert('分析失败: ' + err.message);
    } finally {
        isAnalyzing = false;
        setLoadingState(false);
    }
}

/* ═══════════ 初始化 ═══════════ */

document.addEventListener('DOMContentLoaded', () => {
    const canvas = document.getElementById('canvas3d');
    scene = new AttentionScene(canvas);

    if (BACKEND_MODE === 'api') {
        setEngineBadge('PyTorch API');
    } else {
        setEngineBadge('ONNX Web');
    }

    // ── 悬浮信息 ──
    const infoBadge = document.getElementById('infoBadge');
    const infoText  = document.getElementById('infoText');
    scene.onHover = (layer, head) => {
        if (layer >= 0) {
            infoBadge.hidden = false;
            infoText.textContent = `Layer ${layer + 1}  Head ${head + 1}`;
        } else {
            infoBadge.hidden = true;
        }
    };

    // ── 文件上传 ──
    const zone  = document.getElementById('uploadZone');
    const input = document.getElementById('fileInput');

    zone.addEventListener('click', () => input.click());
    input.addEventListener('change', (e) => {
        if (e.target.files?.[0]) handleFile(e.target.files[0]);
        e.target.value = '';
    });

    // 拖放
    zone.addEventListener('dragover', (e) => { e.preventDefault(); zone.classList.add('drag-over'); });
    zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));
    zone.addEventListener('drop', (e) => {
        e.preventDefault();
        zone.classList.remove('drag-over');
        if (e.dataTransfer.files?.[0]) handleFile(e.dataTransfer.files[0]);
    });

    // ── 配色切换 ──
    document.querySelectorAll('.toggle-btn[data-mode]').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.toggle-btn[data-mode]').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            colorMode = btn.dataset.mode;
            refreshTextures();
        });
    });

    // ── 2D / 3D 切换 ──
    document.querySelectorAll('.toggle-btn[data-view]').forEach(btn => {
        btn.addEventListener('click', () => {
            document.querySelectorAll('.toggle-btn[data-view]').forEach(b => b.classList.remove('active'));
            btn.classList.add('active');
            scene.setMode(btn.dataset.view === '2d');
        });
    });

    // ── Layer 滑块 ──
    const layerSlider = document.getElementById('layerSlider');
    const layerVal   = document.getElementById('layerValue');
    layerSlider.addEventListener('input', () => {
        layerFilter = parseInt(layerSlider.value);
        layerVal.textContent = layerFilter < 0 ? 'All' : layerFilter + 1;
        scene.setFilter(layerFilter, headFilter);
    });

    // ── Head 滑块 ──
    const headSlider = document.getElementById('headSlider');
    const headVal   = document.getElementById('headValue');
    headSlider.addEventListener('input', () => {
        headFilter = parseInt(headSlider.value);
        headVal.textContent = headFilter < 0 ? 'All' : headFilter + 1;
        scene.setFilter(layerFilter, headFilter);
    });

    // ── 透明度滑块 ──
    const opSlider = document.getElementById('opacitySlider');
    const opVal    = document.getElementById('opacityValue');
    let opTimer = null;
    opSlider.addEventListener('input', () => {
        overlayOpacity = parseInt(opSlider.value) / 100;
        opVal.textContent = overlayOpacity.toFixed(1);
        clearTimeout(opTimer);
        opTimer = setTimeout(() => {
            if (colorMode === 'heatmap') refreshTextures();
        }, 80);
    });

    // ── 加载动画 ──
    const dots = document.querySelector('.dots');
    if (dots) {
        let c = 1;
        setInterval(() => { c = (c % 3) + 1; dots.textContent = '.'.repeat(c); }, 500);
    }

    // ── 自动加载默认图片 ──
    (async () => {
        try {
            const res = await fetch(DEFAULT_IMAGE_URL);
            if (!res.ok) return;
            const blob = await res.blob();
            const file = new File([blob], 'default.jpg', { type: blob.type || 'image/jpeg' });
            await handleFile(file);
        } catch (e) {
            console.warn('Default image load skipped:', e);
        }
    })();
});
