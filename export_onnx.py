"""
导出 DINOv3 ViT-S/16 注意力提取模型为单文件 ONNX，用于浏览器端 (onnxruntime-web) 推理。

特性：
- 将 model.py 中的 forward hook 逻辑静态化进计算图，直接输出 12 层 × 6 头 CLS→patch 注意力图。
- 预折叠 LinearKMaskedBias 的 mask 与固定分辨率 RoPE sin/cos，计算图干净无动态控制流。
- 裁剪最后一层仅用于下游特征、不影响注意力的尾部投影与 MLP，减小体积与计算量。
- 支持权重压缩模式（均在 ORT 加载期常量折叠为 FP32，兼顾 WebGPU 与 WASM 100% 兼容）：
  - fp32         : 全精度 (~81 MB)
  - fp16_weights : FP16 存储权重 + Cast->FP32 (~41 MB)
  - int8_weights : 逐通道对称 INT8 存储权重 + Cast->FP32*scale (~21 MB)
- 自动对比 PyTorch AttentionExtractor 与 ONNX Runtime 数值精度及推理耗时。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from dinov3.hub.backbones import dinov3_vits16
from dinov3.layers.attention import rope_apply
from model import WEIGHTS_PATH, N_PREFIX_TOKENS, NUM_HEADS, NUM_LAYERS, AttentionExtractor


class Dinov3AttentionONNX(nn.Module):
    """静态化注意力提取包装模型，直接输出所有层、所有头的 CLS→patch 注意力权重。"""

    def __init__(self, vit: nn.Module, img_size: int = 384):
        super().__init__()
        self.img_size = img_size
        self.patch_size = vit.patch_size
        self.grid_h = img_size // self.patch_size
        self.grid_w = img_size // self.patch_size
        self.num_heads = vit.num_heads
        self.embed_dim = vit.embed_dim
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim ** -0.5

        # 图像标准化参数（输入为 [0, 1] RGB NCHW）
        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
        )

        # Patch embedding & 前缀 token（1 CLS + 4 storage/register）
        self.patch_proj = vit.patch_embed.proj
        self.cls_token = nn.Parameter(vit.cls_token.detach().clone())
        self.storage_tokens = nn.Parameter(vit.storage_tokens.detach().clone())

        # 预计算固定分辨率的 RoPE (sin, cos) 为常量 buffer (fp32)
        with torch.no_grad():
            sin, cos = vit.rope_embed(H=self.grid_h, W=self.grid_w)
        self.register_buffer("rope_sin", sin.to(torch.float32).contiguous())
        self.register_buffer("rope_cos", cos.to(torch.float32).contiguous())

        # 提取各层参数（折叠 LinearKMaskedBias 的 bias_mask）
        self.blocks = nn.ModuleList()
        num_blocks = len(vit.blocks)
        for idx, blk in enumerate(vit.blocks):
            is_last = idx == num_blocks - 1
            self.blocks.append(self._convert_block(blk, is_last=is_last))

    @staticmethod
    def _convert_block(blk: nn.Module, is_last: bool) -> nn.Module:
        mod = nn.Module()
        mod.norm1 = blk.norm1

        # 折叠 LinearKMaskedBias -> 标准 nn.Linear
        old_qkv = blk.attn.qkv
        qkv = nn.Linear(old_qkv.in_features, old_qkv.out_features, bias=(old_qkv.bias is not None))
        with torch.no_grad():
            qkv.weight.copy_(old_qkv.weight)
            if old_qkv.bias is not None:
                if hasattr(old_qkv, "bias_mask") and old_qkv.bias_mask is not None:
                    qkv.bias.copy_(old_qkv.bias * old_qkv.bias_mask.to(old_qkv.bias.dtype))
                else:
                    qkv.bias.copy_(old_qkv.bias)
        mod.qkv = qkv

        # 最后一层只需要计算到 softmax(Q @ K^T / sqrt(d))，后续 proj / MLP 不影响注意力
        mod.is_last = is_last
        if not is_last:
            mod.proj = blk.attn.proj
            mod.ls1 = blk.ls1
            mod.norm2 = blk.norm2
            mod.mlp = blk.mlp
            mod.ls2 = blk.ls2
        return mod

    def _apply_rope(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        prefix = N_PREFIX_TOKENS
        q_prefix = q[:, :, :prefix, :]
        q_patch = rope_apply(q[:, :, prefix:, :], self.rope_sin, self.rope_cos)
        q = torch.cat((q_prefix, q_patch), dim=-2)

        k_prefix = k[:, :, :prefix, :]
        k_patch = rope_apply(k[:, :, prefix:, :], self.rope_sin, self.rope_cos)
        k = torch.cat((k_prefix, k_patch), dim=-2)
        return q, k

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pixel_values: [1, 3, H, W] float32, 值域 [0, 1]
        Returns:
            attentions: [1, 12, 6, grid_h, grid_w] float32, CLS→patch 注意力概率
        """
        x = (pixel_values - self.mean) / self.std
        # [B, 3, H, W] -> [B, C, grid_h, grid_w] -> [B, HW, C]
        x = self.patch_proj(x).flatten(2).transpose(1, 2)

        B = x.shape[0]
        cls = self.cls_token.expand(B, -1, -1)
        reg = self.storage_tokens.expand(B, -1, -1)
        x = torch.cat([cls, reg, x], dim=1)  # [B, N, C]

        N = x.shape[1]
        cls_attns: list[torch.Tensor] = []

        for blk in self.blocks:
            h = blk.norm1(x)
            qkv = blk.qkv(h).reshape(B, N, 3, self.num_heads, self.head_dim)
            q, k, v = torch.unbind(qkv, dim=2)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            q, k = self._apply_rope(q, k)

            attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            attn_weights = F.softmax(attn_weights, dim=-1)

            # CLS token (idx 0) 对所有 patch tokens 的注意力
            cls_attn = attn_weights[:, :, 0, N_PREFIX_TOKENS:]  # [B, heads, HW]
            cls_attns.append(cls_attn.reshape(B, self.num_heads, self.grid_h, self.grid_w))

            if not blk.is_last:
                attn_out = torch.matmul(attn_weights, v)
                attn_out = attn_out.transpose(1, 2).reshape(B, N, self.embed_dim)
                attn_out = blk.proj(attn_out)
                x = x + blk.ls1(attn_out)
                x = x + blk.ls2(blk.mlp(blk.norm2(x)))

        # [B, 12, 6, grid_h, grid_w]
        return torch.stack(cls_attns, dim=1)


def compress_weights_fp16(model: onnx.ModelProto, min_elements: int = 256) -> onnx.ModelProto:
    """将大 FLOAT 权重常量以 FP16 存储，并在使用前插入 Cast(to=FLOAT)（加载时常量折叠为 FP32）。"""
    graph = model.graph
    new_initializers = []
    cast_nodes = []
    replaced: dict[str, str] = {}

    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size >= min_elements and arr.ndim >= 2:
                fp16_name = f"{init.name}__fp16"
                fp16_arr = arr.astype(np.float16)
                new_initializers.append(numpy_helper.from_array(fp16_arr, name=fp16_name))
                cast_out = f"{init.name}__fp32"
                cast_nodes.append(
                    helper.make_node("Cast", inputs=[fp16_name], outputs=[cast_out], to=TensorProto.FLOAT)
                )
                replaced[init.name] = cast_out
                continue
        new_initializers.append(init)

    if replaced:
        for node in graph.node:
            for i, inp in enumerate(node.input):
                if inp in replaced:
                    node.input[i] = replaced[inp]
        del graph.initializer[:]
        graph.initializer.extend(new_initializers)
        existing_nodes = list(graph.node)
        del graph.node[:]
        graph.node.extend(cast_nodes)
        graph.node.extend(existing_nodes)

    return model


def compress_weights_int8(model: onnx.ModelProto, min_elements: int = 256) -> onnx.ModelProto:
    """将大 2D/4D FLOAT 权重做逐通道对称 INT8 存储，并通过 Cast(INT8->FLOAT) * scale 还原。
    加载时由 ONNX Runtime 自动常量折叠为 FP32，运行时 100% 纯 FP32 算子，WebGPU/WASM 全兼容。
    """
    graph = model.graph
    new_initializers = []
    dequant_nodes = []
    replaced: dict[str, str] = {}

    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT:
            arr = numpy_helper.to_array(init)
            if arr.size >= min_elements and arr.ndim >= 2:
                # 对每一输出通道 (axis=0) 单独求 scale，最大程度保留精度
                reduce_axes = tuple(range(1, arr.ndim))
                max_abs = np.max(np.abs(arr), axis=reduce_axes, keepdims=True)
                scale = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float32)
                q_arr = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)

                q_name = f"{init.name}__int8"
                s_name = f"{init.name}__scale"
                f_name = f"{init.name}__cast_fp32"
                out_name = f"{init.name}__dequant_fp32"

                new_initializers.append(numpy_helper.from_array(q_arr, name=q_name))
                new_initializers.append(numpy_helper.from_array(scale, name=s_name))
                dequant_nodes.append(
                    helper.make_node("Cast", inputs=[q_name], outputs=[f_name], to=TensorProto.FLOAT)
                )
                dequant_nodes.append(
                    helper.make_node("Mul", inputs=[f_name, s_name], outputs=[out_name])
                )
                replaced[init.name] = out_name
                continue
        new_initializers.append(init)

    if replaced:
        for node in graph.node:
            for i, inp in enumerate(node.input):
                if inp in replaced:
                    node.input[i] = replaced[inp]
        del graph.initializer[:]
        graph.initializer.extend(new_initializers)
        existing_nodes = list(graph.node)
        del graph.node[:]
        graph.node.extend(dequant_nodes)
        graph.node.extend(existing_nodes)

    return model


def normalize_maps(attns: np.ndarray) -> np.ndarray:
    """逐 (layer, head) min-max 归一化，与 model.py 逻辑一致。"""
    out = np.empty_like(attns, dtype=np.float32)
    for l in range(attns.shape[0]):
        for h in range(attns.shape[1]):
            a = attns[l, h]
            lo, hi = a.min(), a.max()
            out[l, h] = (a - lo) / (hi - lo + 1e-8)
    return out


def verify_onnx(
    onnx_path: Path,
    pt_wrapper: Dinov3AttentionONNX,
    img_size: int,
    test_image_path: Path,
) -> dict:
    """使用 default.jpg 对比 PyTorch 包装模型与 ONNX Runtime（单线程 CPU）的精度与耗时。"""
    img = Image.open(test_image_path).convert("RGB").resize((img_size, img_size), Image.BICUBIC)
    x_np = np.asarray(img, dtype=np.float32) / 255.0  # [H, W, 3]
    x_np = np.transpose(x_np, (2, 0, 1))[None, ...]   # [1, 3, H, W]

    with torch.inference_mode():
        pt_out = pt_wrapper(torch.from_numpy(x_np)).cpu().numpy()[0]  # [12, 6, gh, gw]

    # 单线程模拟无 SharedArrayBuffer 的 GitHub Pages WASM 环境基准
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    t_load = time.perf_counter() - t0

    # Warmup + timing
    ort_out = sess.run(None, {"pixel_values": x_np})[0][0]
    t1 = time.perf_counter()
    ort_out = sess.run(None, {"pixel_values": x_np})[0][0]
    t_infer_1t = time.perf_counter() - t1

    # 原始概率差异 & 归一化后可视化像素差异
    raw_max_diff = float(np.max(np.abs(pt_out - ort_out)))
    pt_norm = normalize_maps(pt_out)
    ort_norm = normalize_maps(ort_out)
    norm_mae = float(np.mean(np.abs(pt_norm - ort_norm)))
    norm_max = float(np.max(np.abs(pt_norm - ort_norm)))
    corr = float(np.corrcoef(pt_norm.ravel(), ort_norm.ravel())[0, 1])

    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    return {
        "file": onnx_path.name,
        "size_mb": round(size_mb, 2),
        "img_size": img_size,
        "grid": f"{pt_out.shape[-2]}x{pt_out.shape[-1]}",
        "load_s": round(t_load, 3),
        "infer_1t_s": round(t_infer_1t, 3),
        "raw_max_diff": raw_max_diff,
        "norm_mae_255": round(norm_mae * 255, 3),
        "norm_max_255": round(norm_max * 255, 2),
        "pearson_r": round(corr, 6),
    }


def export_model(img_size: int, quant: str, output_path: Path) -> Path:
    print(f"[export] Loading PyTorch weights from {WEIGHTS_PATH} ...")
    vit = dinov3_vits16(pretrained=False)
    state_dict = torch.load(WEIGHTS_PATH, map_location="cpu")
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]
    vit.load_state_dict(state_dict, strict=True)
    vit.eval()

    wrapper = Dinov3AttentionONNX(vit, img_size=img_size).eval()

    # 若与 model.py 默认 512 一致，先验证包装类与原 AttentionExtractor 的一致性
    test_img_path = APP_DIR / "default.jpg"
    if img_size == 512 and test_img_path.exists():
        ext = AttentionExtractor()
        ext.load_model()
        img = Image.open(test_img_path).convert("RGB")
        # 用同一个 512 Tensor 验证 wrapper 与原 hook 输出完全一致
        from model import transform
        img_t = transform(img).unsqueeze(0)
        # 反归一化到 [0,1] 测试
        raw_01 = img_t * wrapper.std + wrapper.mean
        with torch.inference_mode():
            w_out = wrapper(raw_01)[0]  # [12, 6, 32, 32]
            ext.attention_maps.clear()
            ext.model.forward_features(img_t.to(ext.device))
            h_out = torch.stack([m[0].reshape(NUM_HEADS, 32, 32) for m in ext.attention_maps], dim=0).cpu()
        diff = float((w_out - h_out).abs().max().item())
        print(f"[check] Wrapper vs PyTorch AttentionExtractor max_abs_diff = {diff:.2e}")

    dummy = torch.rand(1, 3, img_size, img_size, dtype=torch.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fp32 = output_path.with_suffix(".tmp_fp32.onnx")

    print(f"[export] Exporting FP32 ONNX (img_size={img_size}) ...")
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(tmp_fp32),
        input_names=["pixel_values"],
        output_names=["attentions"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )

    # 加载为单文件 ModelProto（避免产生外部 .data 文件）
    proto = onnx.load(str(tmp_fp32), load_external_data=True)
    tmp_fp32.unlink(missing_ok=True)
    for ext_file in tmp_fp32.parent.glob(f"{tmp_fp32.name}*"):
        ext_file.unlink(missing_ok=True)

    if quant == "fp16_weights":
        print("[export] Compressing weights to FP16 (FP32 compute) ...")
        proto = compress_weights_fp16(proto)
    elif quant == "int8_weights":
        print("[export] Compressing weights to per-channel INT8 (FP32 compute) ...")
        proto = compress_weights_int8(proto)
    elif quant != "fp32":
        raise ValueError(f"Unknown quant mode: {quant}")

    onnx.checker.check_model(proto)
    onnx.save_model(proto, str(output_path), save_as_external_data=False)
    print(f"[export] Saved: {output_path} ({output_path.stat().st_size / (1024 * 1024):.2f} MB)")

    if test_img_path.exists():
        stats = verify_onnx(output_path, wrapper, img_size, test_img_path)
        print("[verify]", stats)

    return output_path


def main():
    parser = argparse.ArgumentParser(description="Export DINOv3 ViT-S/16 Attention ONNX model")
    parser.add_argument("--img-size", type=int, default=512, help="Input image size (multiple of 16, default 512)")
    parser.add_argument(
        "--quant",
        choices=["fp32", "fp16_weights", "int8_weights"],
        default="fp16_weights",
        help="Weight storage compression mode (default: fp16_weights)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=APP_DIR / "static" / "models" / "dinov3_vits16_attn.onnx",
        help="Output .onnx file path",
    )
    args = parser.parse_args()
    export_model(args.img_size, args.quant, args.output)


if __name__ == "__main__":
    main()
