"""Pack HiGPTQ (HiF4_G64) + FP8_E4M3FN_ROW_BF16S Qwen3.8-27B into a NInfer v2 artifact."""
from __future__ import annotations
import json, struct, time
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import safe_open

from tools.artifact.container import ArtifactIdentity, ArtifactWriter, ResourceSpec, TensorSpec
from tools.artifact.layouts import align_up, encode_direct, encode_fp8_row_scaled, encoded_size
from tools.convert.qwen3_8_27b.convert import OFFICIAL_RESOURCE_SHA256
from tools.convert.common.quantize import quantize_and_encode

MODEL_DIR = Path("/root/autodl-tmp/Qwen3.8-27B")
QUANT_DIR = Path("/root/autodl-tmp/qwen38-hif4-fp8")
OUT_PATH  = Path("/root/qwen38_hif4_fp8_mtp.ninfer")
FULL_ATTN = set(range(3, 64, 4))

MTP_OBJECTS = (
    ("mtp/input_projection", (5120, 10240), "W8G32_F16S"),
    ("mtp/embedding_norm", (5120,), "BF16"),
    ("mtp/hidden_norm", (5120,), "BF16"),
    ("mtp/layer/input_norm", (5120,), "BF16"),
    ("mtp/layer/attention/query_key_gate_value", (14336, 5120), "W8G32_F16S"),
    ("mtp/layer/attention/query_norm", (256,), "BF16"),
    ("mtp/layer/attention/key_norm", (256,), "BF16"),
    ("mtp/layer/attention/output", (5120, 6144), "W8G32_F16S"),
    ("mtp/layer/post_attention_norm", (5120,), "BF16"),
    ("mtp/layer/mlp/gate_up", (34816, 5120), "W8G32_F16S"),
    ("mtp/layer/mlp/down", (5120, 17408), "W8G32_F16S"),
    ("mtp/final_norm", (5120,), "BF16"),
)

def encode_hif4_g64(codes: torch.Tensor, meta: torch.Tensor) -> bytes:
    """codes: [N, K/2] uint8, meta: [N, K/64] int32/uint32 -> hif4-g64-v1 bytes."""
    c_bytes = codes.contiguous().cpu().numpy().tobytes()
    pad = align_up(len(c_bytes), 256) - len(c_bytes)
    m_bytes = meta.contiguous().cpu().view(torch.uint32).numpy().tobytes()
    return c_bytes + (b"\x00" * pad) + m_bytes

def fp8_row_quantize_cpu(w_bf16: torch.Tensor) -> bytes:
    w = w_bf16.float()
    absmax = w.abs().amax(dim=1)
    scale_bf16 = (absmax / 448.0).clamp(min=2.0**-133).to(torch.bfloat16)
    codes = (w / scale_bf16.float()[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    return encode_fp8_row_scaled(codes, scale_bf16, codes.shape)

def fp8_concat_bytes(items: list[tuple[torch.Tensor, torch.Tensor]]) -> bytes:
    codes = torch.cat([c for c, _ in items], dim=0).contiguous()
    scales = torch.cat([s for _, s in items], dim=0).contiguous()
    return encode_fp8_row_scaled(codes, scales, codes.shape)

def hif4_concat_bytes(items: list[tuple[torch.Tensor, torch.Tensor]]) -> bytes:
    codes = torch.cat([c for c, _ in items], dim=0).contiguous()
    meta = torch.cat([m for _, m in items], dim=0).contiguous()
    return encode_hif4_g64(codes, meta)

def split_q_part(t: torch.Tensor, is_gate: bool) -> torch.Tensor:
    # q_proj [12288, ...] -> [24 heads, 2 (Q, Gate), 256, ...]
    rest = t.shape[1:]
    v = t.view(24, 2, 256, *rest)
    return v[:, 1 if is_gate else 0].reshape(6144, *rest).contiguous()

class SfReader:
    def __init__(self, d: Path):
        self.d = d
        self.wmap = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
        self._h = {}
    def get(self, k: str) -> torch.Tensor:
        sf = self.wmap[k]
        if sf not in self._h:
            self._h[sf] = safe_open(str(self.d / sf), framework="pt", device="cpu")
        return self._h[sf].get_tensor(k)

def main():
    t0 = time.time()
    plan = json.loads((QUANT_DIR / "allocation_plan.json").read_text())["plan"]
    sf = SfReader(MODEL_DIR)

    res_data, specs = {}, []
    for rname in OFFICIAL_RESOURCE_SHA256:
        b = (MODEL_DIR / rname.removeprefix("frontend/")).read_bytes()
        res_data[rname] = b
        specs.append(ResourceSpec(rname, "raw-bytes-v1", len(b)))

    def tspec(name, shape, fmt):
        lay = "contiguous-le-v1" if fmt in ("BF16","FP32","I32") else ("row-scale-v1" if fmt == "FP8_E4M3FN_ROW_BF16S" else "hif4-g64-v1")
        return TensorSpec(name, shape, fmt, lay)

    def fmt_of(name):
        return "FP8_E4M3FN_ROW_BF16S" if plan[name] == "FP8" else "HIF4_G64"

    specs.append(tspec("text/token_embedding", (248320, 5120), "FP8_E4M3FN_ROW_BF16S"))
    for l in range(64):
        p = f"text/layers/{l}/"
        specs.append(tspec(p + "input_norm", (5120,), "BF16"))
        if l in FULL_ATTN:
            specs.append(tspec(p + "attention/query_key_gate_value", (14336, 5120), fmt_of(p + "attention/query_key_gate_value")))
            specs.append(tspec(p + "attention/query_norm", (256,), "BF16"))
            specs.append(tspec(p + "attention/key_norm", (256,), "BF16"))
            specs.append(tspec(p + "attention/output", (5120, 6144), fmt_of(p + "attention/output")))
        else:
            specs.append(tspec(p + "gdn/a_log", (48,), "FP32"))
            specs.append(tspec(p + "gdn/dt_bias", (48,), "FP32"))
            specs.append(tspec(p + "gdn/convolution", (4, 10240), "BF16"))
            specs.append(tspec(p + "gdn/a_b_projection", (96, 5120), "BF16"))
            specs.append(tspec(p + "gdn/query_key_value_z", (16384, 5120), fmt_of(p + "gdn/query_key_value_z")))
            specs.append(tspec(p + "gdn/norm", (128,), "BF16"))
            specs.append(tspec(p + "gdn/output", (5120, 6144), fmt_of(p + "gdn/output")))
        specs.append(tspec(p + "post_attention_norm", (5120,), "BF16"))
        specs.append(tspec(p + "mlp/gate_up", (34816, 5120), fmt_of(p + "mlp/gate_up")))
        specs.append(tspec(p + "mlp/down", (5120, 17408), fmt_of(p + "mlp/down")))
    specs.append(tspec("text/final_norm", (5120,), "BF16"))
    specs.append(tspec("text/output_head", (248320, 5120), "FP8_E4M3FN_ROW_BF16S"))
    for mn, mshape, mfmt in MTP_OBJECTS:
        specs.append(TensorSpec(mn, mshape, mfmt, "row-split-k128-v1" if mfmt.startswith("W8") else "contiguous-le-v1"))

    ident = ArtifactIdentity(model_id="qwen3.8-27b", weights_id="hif4-fp8")
    print(f"Writing {len(specs)} objects to {OUT_PATH}...", flush=True)
    with ArtifactWriter(OUT_PATH, ident, specs) as w:
        for rname, b in res_data.items():
            w.write(rname, b)
        print("Packing text/token_embedding (FP8)...", flush=True)
        w.write("text/token_embedding", fp8_row_quantize_cpu(sf.get("model.language_model.embed_tokens.weight")))
        for l in range(64):
            p, hf = f"text/layers/{l}/", f"model.language_model.layers.{l}."
            lw = torch.load(QUANT_DIR / "layers" / f"layer_{l:02d}.pt", map_location="cpu", weights_only=False)["weights"]
            w.write(p + "input_norm", encode_direct(sf.get(hf + "input_layernorm.weight").to(torch.bfloat16), "BF16"))
            if l in FULL_ATTN:
                qc, qs = lw["q_proj"]["codes"], lw["q_proj"]["scales"]
                kc, ks = lw["k_proj"]["codes"], lw["k_proj"]["scales"]
                vc, vs = lw["v_proj"]["codes"], lw["v_proj"]["scales"]
                w.write(p + "attention/query_key_gate_value", fp8_concat_bytes([
                    (split_q_part(qc, False), split_q_part(qs, False)), (kc, ks),
                    (split_q_part(qc, True), split_q_part(qs, True)), (vc, vs),
                ]))
                w.write(p + "attention/query_norm", encode_direct(sf.get(hf + "self_attn.q_norm.weight").to(torch.bfloat16), "BF16"))
                w.write(p + "attention/key_norm", encode_direct(sf.get(hf + "self_attn.k_norm.weight").to(torch.bfloat16), "BF16"))
                w.write(p + "attention/output", encode_fp8_row_scaled(lw["o_proj"]["codes"], lw["o_proj"]["scales"], lw["o_proj"]["codes"].shape))
            else:
                w.write(p + "gdn/a_log", encode_direct(sf.get(hf + "linear_attn.A_log").to(torch.float32), "FP32"))
                w.write(p + "gdn/dt_bias", encode_direct(sf.get(hf + "linear_attn.dt_bias").to(torch.float32), "FP32"))
                conv = sf.get(hf + "linear_attn.conv1d.weight").squeeze(1).transpose(0, 1).contiguous().to(torch.bfloat16)
                w.write(p + "gdn/convolution", encode_direct(conv, "BF16"))
                ab = torch.cat([sf.get(hf + "linear_attn.in_proj_a.weight"), sf.get(hf + "linear_attn.in_proj_b.weight")], dim=0).contiguous().to(torch.bfloat16)
                w.write(p + "gdn/a_b_projection", encode_direct(ab, "BF16"))
                if lw["in_proj_qkv"]["fmt"] == "HIF4":
                    w.write(p + "gdn/query_key_value_z", hif4_concat_bytes([(lw["in_proj_qkv"]["codes"], lw["in_proj_qkv"]["meta"]), (lw["in_proj_z"]["codes"], lw["in_proj_z"]["meta"])]))
                else:
                    w.write(p + "gdn/query_key_value_z", fp8_concat_bytes([(lw["in_proj_qkv"]["codes"], lw["in_proj_qkv"]["scales"]), (lw["in_proj_z"]["codes"], lw["in_proj_z"]["scales"])]))
                w.write(p + "gdn/norm", encode_direct(sf.get(hf + "linear_attn.norm.weight").to(torch.bfloat16), "BF16"))
                if lw["gdn_out"]["fmt"] == "HIF4":
                    w.write(p + "gdn/output", encode_hif4_g64(lw["gdn_out"]["codes"], lw["gdn_out"]["meta"]))
                else:
                    w.write(p + "gdn/output", encode_fp8_row_scaled(lw["gdn_out"]["codes"], lw["gdn_out"]["scales"], lw["gdn_out"]["codes"].shape))
            w.write(p + "post_attention_norm", encode_direct(sf.get(hf + "post_attention_layernorm.weight").to(torch.bfloat16), "BF16"))
            if lw["gate_proj"]["fmt"] == "HIF4":
                w.write(p + "mlp/gate_up", hif4_concat_bytes([(lw["gate_proj"]["codes"], lw["gate_proj"]["meta"]), (lw["up_proj"]["codes"], lw["up_proj"]["meta"])]))
            else:
                w.write(p + "mlp/gate_up", fp8_concat_bytes([(lw["gate_proj"]["codes"], lw["gate_proj"]["scales"]), (lw["up_proj"]["codes"], lw["up_proj"]["scales"])]))
            if lw["down_proj"]["fmt"] == "HIF4":
                w.write(p + "mlp/down", encode_hif4_g64(lw["down_proj"]["codes"], lw["down_proj"]["meta"]))
            else:
                w.write(p + "mlp/down", encode_fp8_row_scaled(lw["down_proj"]["codes"], lw["down_proj"]["scales"], lw["down_proj"]["codes"].shape))
            if (l + 1) % 16 == 0: print(f"  packed {l+1}/64 ({time.time()-t0:.1f}s)", flush=True)
        w.write("text/final_norm", encode_direct(sf.get("model.language_model.norm.weight").to(torch.bfloat16), "BF16"))
        print("Packing text/output_head (FP8)...", flush=True)
        w.write("text/output_head", fp8_row_quantize_cpu(sf.get("lm_head.weight")))
        print("Packing MTP speculative decoder (W8G32)...", flush=True)
        def enc_w8(t):
            return quantize_and_encode(t, "W8G32_F16S", device="cpu")
        def enc_bf16(t):
            return encode_direct(t.to(torch.bfloat16), "BF16")
        mp = "mtp.layers.0."
        w.write("mtp/input_projection", enc_w8(sf.get("mtp.fc.weight")))
        w.write("mtp/embedding_norm", enc_bf16(sf.get("mtp.pre_fc_norm_embedding.weight")))
        w.write("mtp/hidden_norm", enc_bf16(sf.get("mtp.pre_fc_norm_hidden.weight")))
        w.write("mtp/layer/input_norm", enc_bf16(sf.get(mp + "input_layernorm.weight")))
        qp = sf.get(mp + "self_attn.q_proj.weight")
        qkgv = torch.cat([
            split_q_part(qp, False), sf.get(mp + "self_attn.k_proj.weight"),
            split_q_part(qp, True), sf.get(mp + "self_attn.v_proj.weight")
        ], dim=0).contiguous()
        w.write("mtp/layer/attention/query_key_gate_value", enc_w8(qkgv))
        w.write("mtp/layer/attention/query_norm", enc_bf16(sf.get(mp + "self_attn.q_norm.weight")))
        w.write("mtp/layer/attention/key_norm", enc_bf16(sf.get(mp + "self_attn.k_norm.weight")))
        w.write("mtp/layer/attention/output", enc_w8(sf.get(mp + "self_attn.o_proj.weight")))
        w.write("mtp/layer/post_attention_norm", enc_bf16(sf.get(mp + "post_attention_layernorm.weight")))
        gateup = torch.cat([sf.get(mp + "mlp.gate_proj.weight"), sf.get(mp + "mlp.up_proj.weight")], dim=0).contiguous()
        w.write("mtp/layer/mlp/gate_up", enc_w8(gateup))
        w.write("mtp/layer/mlp/down", enc_w8(sf.get(mp + "mlp.down_proj.weight")))
        w.write("mtp/final_norm", enc_bf16(sf.get("mtp.norm.weight")))
    print(f"PACK_DONE: {OUT_PATH} ({OUT_PATH.stat().st_size / 1024**3:.2f} GiB) in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
