# quant_wob.py (ExLlamaV3 container, /w = the work folder): the Keys 1214 attn.wo_b sidecar (layers 10-35,
# FP8 E4M3 x UE8M0 32x32, sha256 5aa90a52...) -> EXL3 K=6 mul1, the format and bits of the 1214 4.0bpw pack's own wo_b
# (trellis I16 [512, 320, 96], suh F16 [8192], svh F16 [5120], mul1 I32). No calibration data: ExLlamaV3's no-Hessian
# path (the same q_fallback quant6.py used). Writes /w/exl1214kfix/exl3_wo_b_l10_35_1214.safetensors and a report.
# Per layer, all in fp32, decoded with ExLlamaV3's own inference path (LinearEXL3.get_weight_tensor):
#   e_keys  = ||dec(our EXL3 of Keys) - W_keys|| / ||W_keys||    our quantization error against the sidecar
#   e_pack  = ||dec(pack's stock EXL3) - W_stock|| / ||W_stock||  the pack's own EXL3 error ("EXL3 noise")
#   e_ctrl  = our no-Hessian quantizer on W_stock (control, 3 layers)
#   edit    = ||W_keys - W_stock|| / ||W_stock||                  size of the Keys edit
#   c(X)    = coefficient of X along the edit's main output direction d, scaled so c(W_stock) = 1
#   kept    = (1 - c(dec keys)) / (1 - c(W_keys))                 share of the edit that survives quantization
import json, struct, sys, time, torch
sys.path.insert(0, "/w/exllamav3")
from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3
from exllamav3.modules.quant.exl3 import LinearEXL3
from safetensors import safe_open
from safetensors.torch import save_file

D, SRC, PACK = "/w/exl1214kfix", "/w/src", "/w/out"
SIDE = D + "/wo_b_l10_35_1214.safetensors"
dev = torch.device("cuda:0")
LAYERS = list(range(10, 36))
CTRL = {10, 22, 35}
KIN, NOUT, K = 8192, 5120, 6


class ST:
    def __init__(s, p):
        s.p = p
        with open(p, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            s.h = json.loads(f.read(n))
        s.base = 8 + n

    def raw(s, k):
        v = s.h[k]
        a, b = v["data_offsets"]
        with open(s.p, "rb") as f:
            f.seek(s.base + a)
            buf = bytearray(f.read(b - a))
        return v["dtype"], v["shape"], torch.frombuffer(buf, dtype=torch.uint8)


class Dir:
    def __init__(s, d):
        s.d = d
        s.m = json.load(open(d + "/model.safetensors.index.json"))["weight_map"]
        s.f = {}

    def raw(s, k):
        fn = s.m[k]
        if fn not in s.f:
            s.f[fn] = ST(s.d + "/" + fn)
        return s.f[fn].raw(k)


def fp8_block(get, prefix):
    dt, sh, u8 = get(prefix + ".weight")
    assert dt == "F8_E4M3" and sh == [NOUT, KIN], (prefix, dt, sh)
    w = u8.view(torch.float8_e4m3fn).view(*sh).float()
    sdt, ssh, s8 = get(prefix + ".scale")
    assert sdt == "F8_E8M0" and ssh == [NOUT // 32, KIN // 32], (prefix, sdt, ssh)
    e = s8.view(*ssh).to(torch.int32)
    assert int(e.max()) < 255, prefix
    sc = torch.pow(2.0, e.float() - 127.0)
    W = w * sc.repeat_interleave(32, 0).repeat_interleave(32, 1)
    assert torch.isfinite(W).all(), prefix
    return W  # [out 5120, in 8192]


def dec(t, name):
    lin = LinearEXL3(None, KIN, NOUT, None, None, None, t["suh"].to(dev), t["svh"].to(dev), t["trellis"].to(dev), None,
                     t["mul1"].to(dev), None, torch.half, key=name)
    return lin.get_weight_tensor().float().t().contiguous()  # back to [out, in]


def quant(W, name, seed):
    w = W.t().contiguous().to(dev)  # quantize_exl3 takes (in_features, out_features)
    H_data = {"H": torch.zeros(KIN, KIN, dtype=torch.float32, device="meta"), "first_key": name, "count": 0,
              "finalized": False, "num_total": 0, "inf_nan": torch.zeros(2, dtype=torch.long, device=dev), "device": dev}
    qa = {"seed": seed, "K": K, "devices": [0], "device_ratios": None, "apply_out_scales": None,
          "debug_dir": D + "/debug", "mul1": True}
    _, _, t = quantize_exl3(w.clone(), H_data, qa, True, None, False)
    del w
    return {p: t[p].detach() for p in ("trellis", "suh", "svh", "mul1")}, qa


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


side, src = ST(SIDE), Dir(SRC)
pack = Dir(PACK)
assert len([k for k in side.h if k != "__metadata__"]) == 52
out, rows, t0 = {}, [], time.time()
for L in LAYERS:
    name = f"layers.{L}.attn.wo_b"
    Wk = fp8_block(side.raw, name).to(dev)
    Ws = fp8_block(src.raw, name).to(dev)
    # the pack's own stock EXL3 wo_b, as stored
    with safe_open(f"{PACK}/{pack.m[name + '.trellis']}", framework="pt") as f:
        tp = {p: f.get_tensor(f"{name}.{p}") for p in ("trellis", "suh", "svh", "mul1")}
    assert list(tp["trellis"].shape) == [KIN // 16, NOUT // 16, 16 * K] and tp["trellis"].dtype == torch.int16, tp["trellis"].shape
    tk, qa = quant(Wk, name, 1214000 + L)
    for p in ("trellis", "suh", "svh"):
        assert tk[p].shape == tp[p].shape and tk[p].dtype == tp[p].dtype, (name, p, tk[p].shape, tk[p].dtype, tp[p].shape, tp[p].dtype)
    m1k = int(tk["mul1"].view(torch.int32).item()) & 0xFFFFFFFF
    m1p = int(tp["mul1"].view(torch.int32).item()) & 0xFFFFFFFF
    assert m1k == m1p, (m1k, m1p)
    Rk, Rp = dec(tk, name), dec(tp, name)
    # main direction of the edit (output side, 5120-d)
    Dl = Wk - Ws
    U, S, _ = torch.svd_lowrank(Dl, q=6, niter=4)
    d = U[:, 0]
    base = d @ Ws
    nb = (base @ base).item()
    c = lambda X: ((d @ X) @ base).item() / nb
    r = {"layer": L, "e_keys": rel(Rk, Wk), "e_pack": rel(Rp, Ws), "edit": rel(Wk, Ws),
         "rank1_share": (S[0] ** 2).item() / (Dl.norm() ** 2).item(),
         "c_stock": 1.0, "c_keys": c(Wk), "c_dec_keys": c(Rk), "c_dec_pack": c(Rp),
         "dist_dec_keys_to_keys": rel(Rk, Wk), "dist_dec_keys_to_stock": rel(Rk, Ws),
         "fallback": qa.get("q_fallback"), "out_scales": qa.get("apply_out_scales"), "mul1": m1k}
    r["kept"] = (1 - r["c_dec_keys"]) / (1 - r["c_keys"])
    if L in CTRL:
        tc, _ = quant(Ws, name, 1214500 + L)
        r["e_ctrl"] = rel(dec(tc, name), Ws)
        del tc
    for p in ("trellis", "suh", "svh", "mul1"):
        out[f"{name}.{p}"] = tk[p].cpu().contiguous()
    rows.append(r)
    print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}),
          f"t={time.time() - t0:.0f}s", flush=True)
    del Wk, Ws, Rk, Rp, Dl, U, S, tk, tp
    torch.cuda.empty_cache()

save_file(out, D + "/exl3_wo_b_l10_35_1214.safetensors",
          metadata={"format": "pt", "source": "Keys 1214 wo_b_l10_35_1214.safetensors sha256 5aa90a52eda65946",
                    "method": "ExLlamaV3 1.6.3 quantize_exl3 K=6 mul1, no-Hessian fallback"})
mean = lambda k: sum(r[k] for r in rows if k in r) / len([r for r in rows if k in r])
summ = {"layers": len(rows), "tensors": len(out), "mean_e_keys": mean("e_keys"), "max_e_keys": max(r["e_keys"] for r in rows),
        "mean_e_pack": mean("e_pack"), "max_e_pack": max(r["e_pack"] for r in rows), "mean_e_ctrl": mean("e_ctrl"),
        "mean_edit": mean("edit"), "mean_kept": mean("kept"), "min_kept": min(r["kept"] for r in rows),
        "mean_c_keys": mean("c_keys"), "mean_c_dec_keys": mean("c_dec_keys"), "mean_c_dec_pack": mean("c_dec_pack"),
        "mean_rank1_share": mean("rank1_share"), "seconds": round(time.time() - t0, 1)}
json.dump({"rows": rows, "summary": summ}, open(D + "/quant_wob_report.json", "w"), indent=1)
print("SUMMARY", json.dumps(summ), flush=True)
print("SAVED", D + "/exl3_wo_b_l10_35_1214.safetensors", flush=True)
