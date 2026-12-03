#!/usr/bin/env python3
"""Export Peregrine v2 GGUF from vendor Ornith-1.5-35B-A3B weights.

Modes:
  q5-exps (default, 23.75 GiB):
    Keeps Q8_0 trunk/attention/shared-experts/lm_head from vendor Q8_0 GGUF,
    attaches the 65,536-row Q4_0 empirical MTP draft head, strips legacy
    expert_pool metadata so routing stays exact, and quantizes all 123 routed
    expert tensors (41 layers x 3) directly from vendor BF16 safetensors shards
    to Q5_0 using libggml-base.so.

  q8 (35.28 GiB):
    Keeps all vendor Q8_0 tensors untouched, strips legacy expert_pool metadata,
    and attaches the 65,536-row Q4_0 empirical MTP draft head.
"""

import argparse
import ctypes
import json
import shutil
import struct
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import gguf
import numpy as np

GGML_TYPE_Q5_0 = int(gguf.GGMLQuantizationType.Q5_0)
BLOCK_SIZE = 32
Q5_0_TYPE_SIZE = 22
SKIP_KV_SUFFIXES = (".expert_pool_count", ".expert_pool_width")
REPLACE_TENSORS = {"blk.40.nextn.draft_head.weight", "blk.40.nextn.draft_ids.weight"}


def load_ggml_quantizer(lib_path: Path):
    lib = ctypes.CDLL(str(lib_path))
    lib.ggml_quantize_init.argtypes = [ctypes.c_int]
    lib.ggml_quantize_init.restype = None
    lib.ggml_quantize_chunk.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_void_p,
    ]
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_quantize_init(GGML_TYPE_Q5_0)
    return lib


def quantize_q5_0_fast(lib, arr_f32: np.ndarray, threads: int) -> np.ndarray:
    arr = np.ascontiguousarray(arr_f32, dtype=np.float32)
    n_per_row = arr.shape[-1]
    if n_per_row % BLOCK_SIZE != 0:
        raise ValueError(f"Row width {n_per_row} is not a multiple of {BLOCK_SIZE}")
    nrows = arr.size // n_per_row
    out_row_bytes = (n_per_row // BLOCK_SIZE) * Q5_0_TYPE_SIZE
    out = np.empty((*arr.shape[:-1], out_row_bytes), dtype=np.uint8)
    chunk_rows = (nrows + threads - 1) // threads

    def worker(r0: int, r1: int) -> None:
        if r0 >= r1:
            return
        src_ptr = arr.ctypes.data + r0 * n_per_row * 4
        dst_ptr = out.ctypes.data + r0 * out_row_bytes
        nbytes = lib.ggml_quantize_chunk(GGML_TYPE_Q5_0, src_ptr, dst_ptr, 0, r1 - r0, n_per_row, None)
        if nbytes != (r1 - r0) * out_row_bytes:
            raise RuntimeError(f"Unexpected quantized byte count: {nbytes}")

    with ThreadPoolExecutor(max_workers=threads) as pool:
        futs = [pool.submit(worker, i * chunk_rows, min(nrows, (i + 1) * chunk_rows)) for i in range(threads)]
        for fut in futs:
            fut.result()
    return out


def self_test_quantizer(lib) -> None:
    rng = np.random.default_rng(12345)
    sample = rng.standard_normal((4, 8, 2048)).astype(np.float32)
    q_py = gguf.quants.quantize(sample, gguf.GGMLQuantizationType.Q5_0)
    q_c = quantize_q5_0_fast(lib, sample, threads=4)
    assert q_c.shape == q_py.shape and q_c.dtype == q_py.dtype
    d_py = gguf.quants.dequantize(q_py, gguf.GGMLQuantizationType.Q5_0)
    d_c = gguf.quants.dequantize(q_c, gguf.GGMLQuantizationType.Q5_0)
    corr = float(np.corrcoef(d_py.ravel(), d_c.ravel())[0, 1])
    assert corr > 0.99999, f"Q5_0 self-test correlation too low: {corr}"
    print(f"Q5_0 self-test pass (corr={corr:.8f})", flush=True)


def load_safetensors_bf16(path: Path, keys: list[str]) -> dict[str, np.ndarray]:
    result = {}
    with path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_base = 8 + hdr_len
        for key in keys:
            meta = hdr[key]
            if meta["dtype"] != "BF16":
                raise ValueError(f"Unexpected dtype {meta['dtype']} for {key}")
            start, end = meta["data_offsets"]
            f.seek(data_base + start)
            u16 = np.frombuffer(f.read(end - start), dtype=np.uint16)
            result[key] = (u16.astype(np.uint32) << 16).view(np.float32).reshape(meta["shape"])
    return result


def download_file(url: str, dst: Path) -> None:
    subprocess.run(["curl", "-fsSL", "--retry", "5", "--retry-delay", "2", "-o", str(dst), url], check=True)


def build_q5_experts(
    lib,
    src_by_name: dict,
    hf_base: str,
    cache_dir: Path,
    threads: int,
) -> dict[str, tuple[tuple[int, ...], int]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    shard_tmp = cache_dir / "shard.safetensors"
    with urllib.request.urlopen(f"{hf_base}/model.safetensors.index.json", timeout=30) as resp:
        weight_map = json.loads(resp.read().decode("utf-8"))["weight_map"]

    shard_to_keys: dict[str, list[str]] = {}
    for layer in range(40):
        for suffix in ("gate_up_proj", "down_proj"):
            key = f"model.language_model.layers.{layer}.mlp.experts.{suffix}"
            shard_to_keys.setdefault(weight_map[key], []).append(key)

    mtp_packed = ("mtp.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.down_proj")
    if mtp_packed[0] in weight_map:
        for key in mtp_packed:
            shard_to_keys.setdefault(weight_map[key], []).append(key)
    else:
        for exp in range(256):
            for proj in ("gate_proj", "up_proj", "down_proj"):
                key = f"mtp.layers.0.mlp.experts.{exp}.{proj}.weight"
                shard_to_keys.setdefault(weight_map[key], []).append(key)

    quantized_shapes: dict[str, tuple[tuple[int, ...], int]] = {}
    verified_l0 = False

    def save_q5(gguf_name: str, arr_f32: np.ndarray) -> None:
        nonlocal verified_l0
        if gguf_name.startswith("blk.0."):
            ref_t = src_by_name[gguf_name]
            ref_e0 = gguf.quants.dequantize(ref_t.data[0], ref_t.tensor_type)
            corr = float(np.corrcoef(ref_e0.ravel(), arr_f32[0].ravel())[0, 1])
            print(f"Verify {gguf_name}: corr={corr:.6f}", flush=True)
            assert corr > 0.999, f"Axis mismatch on {gguf_name}: corr={corr}"
            verified_l0 = True
        q = quantize_q5_0_fast(lib, arr_f32, threads=threads)
        q.tofile(cache_dir / f"{gguf_name}.bin")
        quantized_shapes[gguf_name] = (q.shape, q.nbytes)

    total_shards = len(shard_to_keys)
    for idx, (shard, keys) in enumerate(sorted(shard_to_keys.items()), 1):
        t0 = time.time()
        download_file(f"{hf_base}/{shard}", shard_tmp)
        dl_s = time.time() - t0
        tensors = load_safetensors_bf16(shard_tmp, keys)
        shard_tmp.unlink(missing_ok=True)

        for key, arr in tensors.items():
            if key.startswith("model.language_model.layers."):
                il = int(key.split(".")[3])
                if key.endswith(".gate_up_proj"):
                    n_ff = arr.shape[1] // 2
                    save_q5(f"blk.{il}.ffn_gate_exps.weight", arr[:, :n_ff, :])
                    save_q5(f"blk.{il}.ffn_up_exps.weight", arr[:, n_ff:, :])
                elif key.endswith(".down_proj"):
                    save_q5(f"blk.{il}.ffn_down_exps.weight", arr)
            elif key == "mtp.layers.0.mlp.experts.gate_up_proj":
                n_ff = arr.shape[1] // 2
                save_q5("blk.40.ffn_gate_exps.weight", arr[:, :n_ff, :])
                save_q5("blk.40.ffn_up_exps.weight", arr[:, n_ff:, :])
            elif key == "mtp.layers.0.mlp.experts.down_proj":
                save_q5("blk.40.ffn_down_exps.weight", arr)

        if "mtp.layers.0.mlp.experts.0.gate_proj.weight" in tensors:
            g = np.stack([tensors[f"mtp.layers.0.mlp.experts.{e}.gate_proj.weight"] for e in range(256)], axis=0)
            u = np.stack([tensors[f"mtp.layers.0.mlp.experts.{e}.up_proj.weight"] for e in range(256)], axis=0)
            d = np.stack([tensors[f"mtp.layers.0.mlp.experts.{e}.down_proj.weight"] for e in range(256)], axis=0)
            save_q5("blk.40.ffn_gate_exps.weight", g)
            save_q5("blk.40.ffn_up_exps.weight", u)
            save_q5("blk.40.ffn_down_exps.weight", d)

        print(f"[{idx:2d}/{total_shards}] {shard} dl={dl_s:.1f}s total={time.time()-t0:.1f}s cached={len(quantized_shapes)}", flush=True)

    assert verified_l0, "Layer 0 verification did not run"
    assert len(quantized_shapes) == 123, f"Expected 123 Q5_0 expert tensors, got {len(quantized_shapes)}"
    return quantized_shapes


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Peregrine v2 GGUF")
    parser.add_argument("--source-q8", required=True, type=Path, help="Vendor Ornith-1.5-35B-Q8_0.gguf")
    parser.add_argument("--output", required=True, type=Path, help="Destination GGUF path")
    parser.add_argument("--draft-ids", required=True, type=Path, help="Path to draft-ids-65536.npy")
    parser.add_argument("--mode", choices=("q5-exps", "q8"), default="q5-exps")
    parser.add_argument("--libggml", type=Path, help="Path to libggml-base.so (required for q5-exps)")
    parser.add_argument("--hf-repo", default="ornith-ai/Ornith-1.5-35B-A3B")
    parser.add_argument("--hf-rev", default="main")
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()

    t_start = time.time()
    reader = gguf.GGUFReader(str(args.source_q8))
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    src_by_name = {t.name: t for t in reader.tensors}

    draft_ids = np.load(args.draft_ids).astype(np.int32, copy=False)
    head = src_by_name["output.weight"]
    print(f"Building Q4_0 draft head ({len(draft_ids)} rows)...", flush=True)
    draft_rows_f32 = gguf.quants.dequantize(head.data[draft_ids], head.tensor_type)
    draft_head_q4 = gguf.quants.quantize(draft_rows_f32, gguf.GGMLQuantizationType.Q4_0)

    cache_dir = args.output.parent / ".q5_cache"
    quantized_shapes: dict[str, tuple[tuple[int, ...], int]] = {}
    if args.mode == "q5-exps":
        if not args.libggml or not args.libggml.exists():
            raise FileNotFoundError(f"libggml-base.so not found: {args.libggml}")
        lib = load_ggml_quantizer(args.libggml)
        self_test_quantizer(lib)
        hf_base = f"https://huggingface.co/{args.hf_repo}/resolve/{args.hf_rev}"
        quantized_shapes = build_q5_experts(lib, src_by_name, hf_base, cache_dir, args.threads)

    block = int(reader.get_field(f"{arch}.block_count").contents()) - 1
    draft_head_name = f"blk.{block}.nextn.draft_head.weight"
    draft_ids_name = f"blk.{block}.nextn.draft_ids.weight"

    tmp_out = args.output.with_suffix(".gguf.part")
    writer = gguf.GGUFWriter(str(tmp_out), arch)
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        if any(field.name.endswith(sfx) for sfx in SKIP_KV_SUFFIXES):
            continue
        if field.name == f"{arch}.nextn_draft_head_count":
            continue
        kind = field.types[0]
        sub_type = field.types[-1] if kind == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), kind, sub_type=sub_type)
    writer.add_uint32(f"{arch}.nextn_draft_head_count", len(draft_ids))

    plan = []
    for t in reader.tensors:
        if t.name in REPLACE_TENSORS:
            continue
        if t.name in quantized_shapes:
            q_shape, q_nbytes = quantized_shapes[t.name]
            writer.add_tensor_info(t.name, q_shape, np.dtype(np.uint8), q_nbytes, gguf.GGMLQuantizationType.Q5_0)
            plan.append((t.name, "q5", None))
        else:
            writer.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
            plan.append((t.name, "orig", t))

    writer.add_tensor_info(
        draft_head_name, draft_head_q4.shape, draft_head_q4.dtype, draft_head_q4.nbytes, gguf.GGMLQuantizationType.Q4_0
    )
    plan.append((draft_head_name, "mem", draft_head_q4))
    writer.add_tensor_info(
        draft_ids_name, draft_ids.shape, draft_ids.dtype, draft_ids.nbytes, gguf.GGMLQuantizationType.I32
    )
    plan.append((draft_ids_name, "mem", draft_ids))

    print(f"Writing {args.output}...", flush=True)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for name, src_kind, payload in plan:
        if src_kind == "q5":
            p = cache_dir / f"{name}.bin"
            writer.write_tensor_data(np.fromfile(p, dtype=np.uint8))
            p.unlink(missing_ok=True)
        elif src_kind == "orig":
            writer.write_tensor_data(payload.data)
        else:
            writer.write_tensor_data(payload)
    writer.close()
    shutil.rmtree(cache_dir, ignore_errors=True)
    tmp_out.rename(args.output)
    size_gib = args.output.stat().st_size / (1024 ** 3)
    print(f"Done: {args.output} ({size_gib:.2f} GiB) in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
