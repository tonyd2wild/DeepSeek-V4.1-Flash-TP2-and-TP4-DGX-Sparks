# measure_wob.py (ExLlamaV3 container, /w = the work folder): proof for the Keys 1214 EXL3 wo_b before any swap.
#  A. per-rank blobs (blobs/r0-3, cut from the stock exl1214 rank indexes) reassembled into full tensors == our EXL3
#     file byte for byte, every slice consistent where ranks share one (suh across column pairs, svh across TP2 ranks).
#  B. the reassembled tensors decoded with ExLlamaV3's inference path vs the Keys sidecar (FP8 x UE8M0, exact in fp32):
#     e_keys = ||dec - W_keys|| / ||W_keys||, against the "EXL3 noise" of the pack's own wo_b vs the ORIGINAL 1214 wo_b
#     (e_pack) and our same no-Hessian quantizer run on the original (e_ctrl, 3 layers).
#  C. the edit survives: c(X) = coefficient of X along the edit's main output direction d (top left singular vector of
#     W_keys - W_stock), scaled so c(W_stock) = 1; kept = (1 - c(dec)) / (1 - c(W_keys)); c(dec pack) should stay ~1.
import json, os, struct, sys, time, torch
sys.path.insert(0, "/w/exllamav3")
from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3
from exllamav3.modules.quant.exl3 import LinearEXL3
from safetensors import safe_open

D, PACK = "/w/exl1214kfix", "/w/out"
dev = torch.device("cuda:0")
LAYERS, CTRL = list(range(10, 36)), {10, 22, 35}
KIN, NOUT, K = 8192, 5120, 6
SENT = -(1 << 20)  # outside int16, so an unfilled trellis slot can never pass for data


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


def fp8_block(get, prefix):
    dt, sh, u8 = get(prefix + ".weight")
    assert dt == "F8_E4M3" and sh == [NOUT, KIN], (prefix, dt, sh)
    w = u8.view(torch.float8_e4m3fn).view(*sh).float()
    sdt, ssh, s8 = get(prefix + ".scale")
    assert sdt == "F8_E8M0" and ssh == [NOUT // 32, KIN // 32], (prefix, sdt, ssh)
    e = s8.view(*ssh).to(torch.int32)
    assert int(e.max()) < 255, prefix
    W = w * torch.pow(2.0, e.float() - 127.0).repeat_interleave(32, 0).repeat_interleave(32, 1)
    assert torch.isfinite(W).all(), prefix
    return W


def dec(t, name):
    lin = LinearEXL3(None, KIN, NOUT, None, None, None, t["suh"].to(dev), t["svh"].to(dev), t["trellis"].to(dev), None,
                     t["mul1"].to(dev), None, torch.half, key=name)
    return lin.get_weight_tensor().float().t().contiguous()


def quant(W, name, seed):
    w = W.t().contiguous().to(dev)
    H_data = {"H": torch.zeros(KIN, KIN, dtype=torch.float32, device="meta"), "first_key": name, "count": 0,
              "finalized": False, "num_total": 0, "inf_nan": torch.zeros(2, dtype=torch.long, device=dev), "device": dev}
    qa = {"seed": seed, "K": K, "devices": [0], "device_ratios": None, "apply_out_scales": None,
          "debug_dir": D + "/debug", "mul1": True}
    _, _, t = quantize_exl3(w.clone(), H_data, qa, True, None, False)
    return {p: t[p].detach() for p in ("trellis", "suh", "svh", "mul1")}


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def rng(s):
    a, b = s.strip("()").split(",")
    return int(a), int(b)


# ---- A. reassemble from the rank blobs ------------------------------------------------------------------------------
ours = {}
with safe_open(D + "/exl3_wo_b_l10_35_1214.safetensors", framework="pt") as f:
    for k in f.keys():
        ours[k] = f.get_tensor(k)
asm = {L: {"trellis": torch.full((KIN // 16, NOUT // 16, 16 * K), SENT, dtype=torch.int32),
           "suh": torch.full((KIN,), float("nan"), dtype=torch.float32),
           "svh": torch.full((NOUT,), float("nan"), dtype=torch.float32)} for L in LAYERS}
blob_rows = conflicts = 0
for g in range(4):
    man = json.load(open(f"{D}/blobs/r{g}/manifest.json"))
    for r in man:
        name = r["name"]
        base, a, b, kind = name.split("|")
        L = int(base.split(".")[1])
        o0, o1 = rng(a)
        i0, i1 = rng(b)
        raw = open(f"{D}/blobs/r{g}/{r['file']}", "rb").read()
        assert len(raw) == r["nbytes"], name
        t = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
        if kind == "tr":
            v = t.view(torch.int16).view(i1 // 16 - i0 // 16, o1 // 16 - o0 // 16, 16 * K).to(torch.int32)
            dst = asm[L]["trellis"][i0 // 16:i1 // 16, o0 // 16:o1 // 16, :]
        elif kind == "suh":
            v, dst = t.view(torch.float16).float(), asm[L]["suh"][i0:i1]
        else:
            v, dst = t.view(torch.float16).float(), asm[L]["svh"][o0:o1]
        filled = (dst != SENT) if kind == "tr" else ~torch.isnan(dst)
        conflicts += int((filled & (dst != v)).sum())
        dst.copy_(v)
        blob_rows += 1
A = {"blob_rows": blob_rows, "slice_conflicts": conflicts, "layers_byte_equal": 0, "unfilled": 0}
for L in LAYERS:
    n = f"layers.{L}.attn.wo_b"
    A["unfilled"] += int((asm[L]["trellis"] == SENT).sum()) + int(torch.isnan(asm[L]["suh"]).sum()) + int(torch.isnan(asm[L]["svh"]).sum())
    eq = (torch.equal(asm[L]["trellis"].to(torch.int16), ours[n + ".trellis"])
          and torch.equal(asm[L]["suh"].half(), ours[n + ".suh"]) and torch.equal(asm[L]["svh"].half(), ours[n + ".svh"]))
    A["layers_byte_equal"] += int(eq)
print("A", json.dumps(A), flush=True)

# ---- B + C ------------------------------------------------------------------------------------------------------------
side, stock = ST(D + "/wo_b_l10_35_1214.safetensors"), ST(D + "/stock_wob_l10_35.safetensors")
pidx = json.load(open(PACK + "/model.safetensors.index.json"))["weight_map"]
rows, t0 = [], time.time()
for L in LAYERS:
    n = f"layers.{L}.attn.wo_b"
    Wk, Ws = fp8_block(side.raw, n).to(dev), fp8_block(stock.raw, n).to(dev)
    tk = {"trellis": asm[L]["trellis"].to(torch.int16), "suh": asm[L]["suh"].half(), "svh": asm[L]["svh"].half(),
          "mul1": ours[n + ".mul1"]}
    with safe_open(f"{PACK}/{pidx[n + '.trellis']}", framework="pt") as f:
        tp = {p: f.get_tensor(f"{n}.{p}") for p in ("trellis", "suh", "svh", "mul1")}
    Rk, Rp = dec(tk, n), dec(tp, n)
    Dl = Wk - Ws
    U, S, _ = torch.svd_lowrank(Dl, q=6, niter=6)
    d = U[:, 0]
    base = d @ Ws
    nb = (base @ base).item()
    c = lambda X: ((d @ X) @ base).item() / nb
    r = {"layer": L, "e_keys": rel(Rk, Wk), "e_pack": rel(Rp, Ws), "edit": rel(Wk, Ws),
         "dec_keys_to_stock": rel(Rk, Ws), "dec_pack_to_keys": rel(Rp, Wk),
         "rank1_share": (S[0] ** 2).item() / (Dl.norm() ** 2).item(),
         "c_keys": c(Wk), "c_dec_keys": c(Rk), "c_dec_pack": c(Rp)}
    r["kept"] = (1 - r["c_dec_keys"]) / (1 - r["c_keys"])
    if L in CTRL:
        r["e_ctrl"] = rel(dec(quant(Ws, n, 1214500 + L), n), Ws)
    rows.append(r)
    print(json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}), f"t={time.time() - t0:.0f}s", flush=True)
    del Wk, Ws, Rk, Rp, Dl, U, S
    torch.cuda.empty_cache()
mean = lambda k: sum(r[k] for r in rows if k in r) / len([r for r in rows if k in r])
summ = {"A": A, "layers": len(rows), "mean_e_keys": mean("e_keys"), "max_e_keys": max(r["e_keys"] for r in rows),
        "mean_e_pack": mean("e_pack"), "max_e_pack": max(r["e_pack"] for r in rows), "mean_e_ctrl": mean("e_ctrl"),
        "mean_edit": mean("edit"), "min_edit": min(r["edit"] for r in rows),
        "mean_dec_keys_to_stock": mean("dec_keys_to_stock"), "mean_dec_pack_to_keys": mean("dec_pack_to_keys"),
        "mean_c_keys": mean("c_keys"), "mean_c_dec_keys": mean("c_dec_keys"), "mean_c_dec_pack": mean("c_dec_pack"),
        "mean_kept": mean("kept"), "min_kept": min(r["kept"] for r in rows), "max_kept": max(r["kept"] for r in rows),
        "mean_rank1_share": mean("rank1_share"), "seconds": round(time.time() - t0, 1)}
summ["PASS"] = (A["blob_rows"] == 312 and A["slice_conflicts"] == 0 and A["unfilled"] == 0 and A["layers_byte_equal"] == 26
                and summ["max_e_keys"] <= 1.25 * summ["max_e_pack"] + 1e-3 and summ["min_kept"] > 0.9)
json.dump({"rows": rows, "summary": summ}, open(D + "/measure_wob_report.json", "w"), indent=1)
print("SUMMARY", json.dumps(summ), flush=True)
