# quant6.py (ExLlamaV3 container, /w = the work folder): EXL3-encode the six modules the 1214 4.0bpw pack left as F16, at the
# bits bertholomus 1017 4.0bpw used (engram.wkv K=6, indexer.wk K=8), mul1 codebook, from the ORIGINAL 1214 tensors
# (engram.wkv: FP8 E4M3 x E8M0 32x32 block scales, exact in fp32; indexer.wk: BF16). No calibration data for these:
# ExLlamaV3's no-Hessian path (q_fallback, the one convert takes for a module it saw no activations for).
import json, struct, sys, torch
sys.path.insert(0, "/w/exllamav3")
from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3
from exllamav3.modules.quant.exl3 import LinearEXL3
from safetensors.torch import save_file

D = "/w/exl1214fix"
dev = torch.device("cuda:0")


def load(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        raw = f.read()
    out = {}
    for k, v in h.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        out[k] = (v["dtype"], v["shape"], torch.frombuffer(bytearray(raw[a:b]), dtype=torch.uint8).clone())
    return out


src = load(D + "/orig6.safetensors")


def as_f32(name):
    dt, sh, u8 = src[name + ".weight"]
    if dt == "BF16":
        return u8.view(torch.bfloat16).view(*sh).float()
    assert dt == "F8_E4M3"
    w = u8.view(torch.float8_e4m3fn).view(*sh).float()
    sdt, ssh, s8 = src[name + ".scale"]
    assert sdt == "F8_E8M0"
    sc = torch.pow(2.0, s8.view(*ssh).to(torch.int32).float() - 127.0)
    return w * sc.repeat_interleave(32, 0).repeat_interleave(32, 1)


jobs = [("layers.1.engram.wkv", 6), ("layers.14.engram.wkv", 6)] + [(f"layers.{l}.attn.indexer.wk", 8) for l in (2, 8, 14, 20)]
out = {}
report = []
for i, (name, K) in enumerate(jobs):
    W = as_f32(name)  # [out, in] as stored
    assert torch.isfinite(W).all()
    w = W.t().contiguous().to(dev)  # quantize_exl3 takes (in_features, out_features)
    kin, nout = w.shape
    H_data = {"H": torch.zeros(kin, kin, dtype=torch.float32, device="meta"), "first_key": name, "count": 0,
              "finalized": False, "num_total": 0, "inf_nan": torch.zeros(2, dtype=torch.long, device=dev), "device": dev}
    qa = {"seed": 1214 + i, "K": K, "devices": [0], "device_ratios": None, "apply_out_scales": None,
          "debug_dir": D + "/debug", "mul1": True}
    wq, perr, t = quantize_exl3(w.clone(), H_data, qa, True, None, False)
    # decode the stored parts with ExLlamaV3's own inference path and compare with the original
    lin = LinearEXL3(None, kin, nout, None, None, None, t["suh"], t["svh"], t["trellis"], None, t.get("mul1"), None,
                     torch.half, key=name)
    rec = lin.get_weight_tensor().float()
    nmse = ((rec - w).square().sum() / w.square().sum()).item()
    nmse_q = ((wq.float() - w).square().sum() / w.square().sum()).item()
    m1 = int(t["mul1"].view(torch.int32).item()) & 0xFFFFFFFF if "mul1" in t else None
    line = (f"{name} K={K} in={kin} out={nout} trellis={tuple(t['trellis'].shape)} {t['trellis'].dtype} "
            f"suh={tuple(t['suh'].shape)} svh={tuple(t['svh'].shape)} mul1={m1} nmse_decode={nmse:.3e} "
            f"nmse_q={nmse_q:.3e} fallback={qa.get('q_fallback')} out_scales={qa.get('apply_out_scales')}")
    print(line, flush=True)
    report.append(line)
    for p in ("trellis", "suh", "svh", "mul1"):
        out[f"{name}.{p}"] = t[p].detach().cpu().contiguous()
    del w, wq, rec, lin
    torch.cuda.empty_cache()
save_file(out, D + "/exl3_6.safetensors", metadata={"format": "pt"})
with open(D + "/quant6_report.txt", "w") as f:
    f.write("\n".join(report) + "\n")
print("SAVED", D + "/exl3_6.safetensors")
