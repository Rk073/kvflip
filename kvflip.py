#!/usr/bin/env python3
"""
kvflip.py - flip one bit in an LLM's KV cache, raw or compressed in the cuSZp 1D layout,
and see whether the model's answer changes.

  python kvflip.py selftest                         tiny random model, no download, no GPU
  python kvflip.py dump --out kv.npy                save one real KV tensor for pilot_cuszp_bitflip.py
  python kvflip.py run  --trials 20 --out runs/a.jsonl   fault trials (add --model, --prompts, --rel ...)
  python kvflip.py summary runs/a.jsonl             table with 95% intervals
  python kvflip.py cuda --lib .../libcuSZp.so       compare this codec with the real cuSZp library (needs a GPU)

What it is: a PyTorch re-implementation of the 1D f32 "fixed" and "plain" stream layout read from
github.com/szcompressor/cuSZp (src/cuSZp_kernels_1D_f32.cu). It is NOT the CUDA code. Use the `cuda`
command to check that the two agree before you claim anything about cuSZp itself.
  stream = [1 size byte per 32-value block][per non-zero block: 4 sign bytes + 4*size bit-plane bytes]
  a block's position = sum of (4 + 4*size) over ALL earlier blocks
Reads past the end of the stream are treated as zeros here; a GPU may crash instead.
"""
import argparse, json, math, os, random, time, warnings
import torch

warnings.filterwarnings("ignore", category=FutureWarning)

BLOCK, GROUP = 32, 32 * 1024          # cuSZp: 32 values per block, 1024 blocks per GPU block
W = [128, 64, 32, 16, 8, 4, 2, 1]


# ---------------------------------------------------------------- codec
def quantize(x, eb):                  # same rounding as quantization() in the kernel, in float32
    f32 = lambda y: torch.tensor(y, dtype=torch.float32, device=x.device)
    v = x * (f32(0.5) / f32(eb))
    return torch.trunc(v + 0.5).to(torch.int32) - (v < -0.5).to(torch.int32)


def cost(size):
    return torch.where(size > 0, 4 + 4 * size, torch.zeros_like(size))


def compress(x, eb, mode):
    """x: 1D float32, length a multiple of GROUP. Returns (uint8 stream, number of blocks)."""
    q = quantize(x, eb).long().reshape(-1, BLOCK)
    if mode == "plain":
        q = torch.diff(q, dim=1, prepend=torch.zeros_like(q[:, :1]))
    a, nb = q.abs(), len(q)
    m = a.max(1).values
    size = torch.zeros(nb, dtype=torch.long, device=x.device)
    for i in range(32):
        size += (m >> i) > 0
    ofs = torch.cumsum(cost(size), 0)
    buf = torch.zeros(nb + int(ofs[-1]), dtype=torch.uint8, device=x.device)
    buf[:nb] = size.to(torch.uint8)
    ofs = ofs - cost(size)
    w = torch.tensor(W, device=x.device)
    for s in torch.unique(size).tolist():
        if s == 0:
            continue
        ix = torch.where(size == s)[0]
        planes = torch.stack([(q[ix] < 0).long()] + [(a[ix] >> i) & 1 for i in range(s)], 1)
        by = (planes.reshape(len(ix), s + 1, 4, 8) * w).sum(-1).reshape(len(ix), -1).to(torch.uint8)
        buf[(nb + ofs[ix])[:, None] + torch.arange(by.shape[1], device=x.device)] = by
    return buf, nb


def decompress(buf, nb, eb, mode, anchors=None):
    """Returns (float32 values, stream length implied by the size bytes)."""
    size = buf[:nb].long()
    c = cost(size)
    ofs = torch.cumsum(c, 0) - c
    if anchors is not None:           # restart the running sum every 1024 blocks
        g = torch.arange(nb, device=buf.device) // 1024
        ofs = ofs - ofs[g * 1024] + anchors[g]
    out = torch.zeros(nb, BLOCK, dtype=torch.long, device=buf.device)
    sh = torch.arange(7, -1, -1, device=buf.device)
    for s in torch.unique(size).tolist():
        if s == 0:
            continue
        ix, n = torch.where(size == s)[0], 4 + 4 * min(s, 32)
        pos = (nb + ofs[ix])[:, None] + torch.arange(n, device=buf.device)
        by = torch.where(pos < len(buf), buf[pos.clamp(max=len(buf) - 1)].long(), 0)
        bits = ((by[..., None] >> sh) & 1).reshape(len(ix), -1, BLOCK)
        v = (bits[:, 1:] << torch.arange(bits.shape[1] - 1, device=buf.device)[None, :, None]).sum(1)
        out[ix] = torch.where(bits[:, 0] == 1, -v, v)
    if mode == "plain":
        out = torch.cumsum(out, 1)
    out = (out + 2 ** 31) % 2 ** 32 - 2 ** 31              # int32 wrap-around, as in the kernel
    return (out.float() * eb * 2).reshape(-1), nb + int(c.sum())


def anchors_of(buf, nb):
    c = cost(buf[:nb].long())
    return (torch.cumsum(c, 0) - c)[::1024].clone()


def flatten(t):
    x = t.float().contiguous().reshape(-1)
    pad = -len(x) % GROUP
    return torch.cat([x, x.new_zeros(pad)]) if pad else x


# ---------------------------------------------------------------- model helpers
def cache_tensors(pkv):
    """[(K, V), ...] for the cache classes used by old and new transformers versions."""
    if hasattr(pkv, "layers"):
        return [(l.keys, l.values) for l in pkv.layers]
    if hasattr(pkv, "key_cache"):
        return list(zip(pkv.key_cache, pkv.value_cache))
    return [(l[0], l[1]) for l in pkv]


def make_cache(pairs):
    from transformers import DynamicCache
    c = DynamicCache()
    for i, (k, v) in enumerate(pairs):
        c.update(k, v, i)
    return c


@torch.no_grad()
def prefill(model, ids):
    return [(k.clone(), v.clone()) for k, v in cache_tensors(model(ids[:, :-1], use_cache=True).past_key_values)]


@torch.no_grad()
def decode(model, ids, pairs, n):
    """Greedy decode n tokens from a given KV cache of ids[:-1]. The caller's tensors are not modified."""
    pkv, cur, out, L = make_cache(pairs), ids[:, -1:], [], ids.shape[1] - 1
    for i in range(n):
        mask = torch.ones(1, L + i + 1, dtype=torch.long, device=ids.device)
        pos = torch.tensor([[L + i]], device=ids.device)
        o = model(cur, past_key_values=pkv, use_cache=True, attention_mask=mask, position_ids=pos)
        pkv, logits = o.past_key_values, o.logits[:, -1]
        if not torch.isfinite(logits).all():
            return out, True
        cur = logits.argmax(-1, keepdim=True)
        out.append(int(cur))
    return out, False


def load(name, dtype=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = getattr(torch, dtype) if dtype else (torch.float16 if dev == "cuda" else torch.float32)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dt).to(dev).eval()
    print(f"model {name} | {dev} {torch.cuda.get_device_name(0) if dev == 'cuda' else ''} | {dt} | torch {torch.__version__}")
    return model, tok, dev


def prompts(path):
    return [json.loads(l)["prompt"] for l in open(path, encoding="utf-8") if l.strip()]


def answer(text):
    w = text.strip().split()
    w = w[0].strip(".,:;!").lower() if w else ""
    return w if w in ("yes", "no") else "other"


# ---------------------------------------------------------------- one fault
def flip_bit(buf, lo, hi, rng):
    b = rng.randrange(lo * 8, hi * 8)
    f = buf.clone()
    f[b // 8] ^= 1 << (b % 8)
    return f, b


def faulty_tensor(t, target, rel, rng, use_anchors):
    """Returns (clean tensor as the model would see it, faulty tensor, info)."""
    if target == "raw":
        h = t.half().contiguous()
        f = h.clone().reshape(-1)
        i, bit = rng.randrange(len(f)), rng.randrange(16)
        f.view(torch.int16)[i] ^= (1 << bit) if bit < 15 else -32768
        return h.to(t.dtype), f.reshape(t.shape).to(t.dtype), dict(bit=bit, caught=False, stored_bytes=2 * len(f), raw_bytes=2 * len(f))
    mode, region = target.split("-")
    x = flatten(t)
    eb = rel * float(x.max() - x.min())
    buf, nb = compress(x, eb, mode)
    anc = anchors_of(buf, nb) if use_anchors else None
    clean, _ = decompress(buf, nb, eb, mode)
    f, b = flip_bit(buf, *((0, nb) if region == "size" else (nb, len(buf))), rng)
    bad, implied = decompress(f, nb, eb, mode, anc)
    n = t.numel()
    back = lambda y: y[:n].reshape(t.shape).half().to(t.dtype)
    return back(clean), back(bad), dict(bit=b, caught=implied != len(buf), stored_bytes=len(buf), raw_bytes=2 * n, size_share=nb / len(buf))


def lossy(t, target, rel):
    if target == "raw":
        return t.half().to(t.dtype)
    x = flatten(t)
    eb = rel * float(x.max() - x.min())
    y, _ = decompress(*compress(x, eb, target.split("-")[0]), eb, target.split("-")[0])
    return y[:t.numel()].reshape(t.shape).half().to(t.dtype)


TARGETS = ["raw", "fixed-size", "fixed-data", "plain-size", "plain-data"]


# ---------------------------------------------------------------- commands
def run(a, model=None, tok=None, plist=None):
    if model is None:
        model, tok, _ = load(a.model, a.dtype)
        plist = prompts(a.prompts)
    dev = next(model.parameters()).device
    rng, plist = random.Random(a.seed), plist[: a.n_prompts]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    text = (lambda t: tok.decode(t)) if tok else (lambda t: " ".join(map(str, t)))
    t0, n = time.time(), 0
    with open(a.out, "w") as fo:
        for pi, p in enumerate(plist):
            ids = tok(p, return_tensors="pt").input_ids.to(dev) if tok else p.to(dev)
            pairs = prefill(model, ids)
            full, _ = decode(model, ids, pairs, a.new_tokens)
            base = {}
            for tg in a.targets:
                key = tg.split("-")[0]
                if key not in base:       # whole cache compressed, no fault: the fair baseline for this format
                    lp = [(lossy(k, tg, a.rel), lossy(v, tg, a.rel)) for k, v in pairs]
                    base[key] = (lp, *decode(model, ids, lp, a.new_tokens))
                lp, ref, broken = base[key]
                if broken:
                    print(f"prompt {pi + 1}: {key} gives NaN with NO fault, so its trials are skipped")
                    continue
                for _ in range(max(1, a.trials // len(plist))):
                    layer, kv = rng.randrange(len(pairs)), rng.randrange(2)
                    t = pairs[layer][kv]
                    clean, bad, info = faulty_tensor(t, tg, a.rel, rng, a.anchors)
                    fp = list(lp)
                    fp[layer] = (bad, lp[layer][1]) if kv == 0 else (lp[layer][0], bad)
                    out, nan = decode(model, ids, fp, a.new_tokens)
                    fo.write(json.dumps(dict(
                        prompt=pi, target=tg, rel=a.rel, anchors=a.anchors, layer=layer, tensor="KV"[kv], **info,
                        values_changed=float((bad != clean).float().mean()), nan=nan,
                        no_fault_same_as_uncompressed=ref == full,
                        answer_changed=nan or answer(text(out)) != answer(text(ref)),
                        text_changed=nan or out != ref, out=text(out), ref=text(ref))) + "\n")
                    fo.flush()
                    n += 1
            el = time.time() - t0
            print(f"prompt {pi + 1}/{len(plist)}  {n} trials  {el / max(n, 1):.2f} s/trial", flush=True)
    summary([a.out])


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / 2 / n) / d, z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / d
    return f"{100 * p:5.1f}% [{100 * max(0, c - h):4.1f}, {100 * min(1, c + h):5.1f}]"


def summary(paths):
    """'broken' = NaN/inf in the output: any NaN check would notice. 'silent' = changed with no such warning."""
    rows = [json.loads(l) for p in paths for l in open(p)]
    print(f"\n{'target':11s} {'trials':>6s}  {'broken (NaN) [95% CI]':24s} {'SILENT answer change':24s} {'SILENT text change':24s} {'cache hit':>9s} {'caught':>9s}")
    any_bad = {}
    for tg in TARGETS:
        r = [x for x in rows if x["target"] == tg]
        if r:
            n = len(r)
            any_bad[tg] = sum(x["answer_changed"] for x in r) / n
            print(f"{tg:11s} {n:6d}  {wilson(sum(x['nan'] for x in r), n):24s} "
                  f"{wilson(sum(x['answer_changed'] and not x['nan'] for x in r), n):24s} "
                  f"{wilson(sum(x['text_changed'] and not x['nan'] for x in r), n):24s} "
                  f"{100 * sum(x['values_changed'] for x in r) / n:8.2f}% {sum(x['caught'] for x in r):4d}/{n}")
    print("cache hit = mean share of the hit tensor whose values changed. caught = stream length no longer matches.")
    print("\nCompression alone, no fault (share of prompts whose text stayed the same as uncompressed):")
    for m in ("raw", "fixed", "plain"):
        d = {(x["prompt"], x["rel"]): x["no_fault_same_as_uncompressed"] for x in rows if x["target"].split("-")[0] == m}
        if d:
            print(f"  {m:6s} {sum(d.values())}/{len(d)}")
    out = []
    for m in ("fixed", "plain"):
        r = [x for x in rows if x["target"].startswith(m) and "size_share" in x]
        if r and f"{m}-size" in any_bad and f"{m}-data" in any_bad:
            s = sum(x["size_share"] for x in r) / len(r)
            sm = sum(x["stored_bytes"] / x["raw_bytes"] for x in r) / len(r)
            p = s * any_bad[f"{m}-size"] + (1 - s) * any_bad[f"{m}-data"]
            out.append(f"  {m:6s} {100 * p:6.3f}% per flip;  {100 * p * sm:6.3f}% after scaling for its smaller size ({sm:.2f} of raw)")
    if out:
        print("\nOne flip at a RANDOM place, chance the answer changes or breaks (estimates, no interval):")
        if "raw" in any_bad:
            print(f"  raw    {100 * any_bad['raw']:6.3f}% per flip")
        print("\n".join(out))


def dump(a):
    import numpy as np
    model, tok, dev = load(a.model, a.dtype)
    ids = tok(prompts(a.prompts)[0], return_tensors="pt").input_ids.to(dev)
    pairs = prefill(model, ids)
    layer = len(pairs) // 2 if a.layer is None else a.layer
    t = pairs[layer]["KV".index(a.tensor)]
    np.save(a.out, t.float().cpu().numpy())
    print(f"saved layer {layer} {a.tensor}, shape {tuple(t.shape)}, to {a.out}")


def cuda(a):
    """Same input through this codec and the real library: streams and faulty outputs should match."""
    import ctypes as C
    class U3(C.Structure):
        _fields_ = [("x", C.c_uint), ("y", C.c_uint), ("z", C.c_uint)]
    lib = C.CDLL(os.path.abspath(a.lib))
    lib.cuSZp_compress.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.POINTER(C.c_size_t), C.c_float, C.c_int, U3, C.c_int, C.c_int, C.c_void_p]
    lib.cuSZp_decompress.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_size_t, C.c_float, C.c_int, U3, C.c_int, C.c_int, C.c_void_p]
    lib.cuSZp_compress.restype = lib.cuSZp_decompress.restype = None
    comp = lib.cuSZp_compress
    def real_decode(stream, size, n, eb, m):
        y = torch.zeros(n, device="cuda")
        torch.cuda.synchronize()
        lib.cuSZp_decompress(y.data_ptr(), stream.data_ptr(), n, size, eb, 1, U3(1, 1, 1), 0, m, None)
        torch.cuda.synchronize()
        return y
    torch.manual_seed(0)
    x = torch.randn(GROUP * 32, device="cuda")
    eb, rng, ok = 0.01 * float(x.max() - x.min()), random.Random(0), True
    print("Real cuSZp library against this script:")
    for m, mode in enumerate(("fixed", "plain")):
        d, sz = torch.zeros(x.numel() * 8, dtype=torch.uint8, device="cuda"), C.c_size_t(0)
        torch.cuda.synchronize()
        comp(x.data_ptr(), d.data_ptr(), x.numel(), C.byref(sz), eb, 1, U3(1, 1, 1), 0, m, None)
        torch.cuda.synchronize()
        mine, nb = compress(x, eb, mode)
        real = d[: sz.value]
        same = len(mine) == len(real) and bool((mine == real).all())
        ok &= same
        print(f"{mode}: library {sz.value} bytes, script {len(mine)} bytes, identical stream: {same}")
        clean = real_decode(d, sz.value, x.numel(), eb, m)
        for region, lo, hi in (("size byte", 0, nb), ("data bit", nb, sz.value)):
            hit, agree = [], 0
            for _ in range(20):
                f, _b = flip_bit(d, lo, hi, rng)          # bytes past the stream are zero in this buffer
                y = real_decode(f, sz.value, x.numel(), eb, m)
                mine_y, _ = decompress(f[: sz.value], nb, eb, mode)
                hit.append(float((y != clean).float().mean()))
                agree += bool(torch.isclose(y, mine_y, rtol=1e-4, atol=eb * 1e-2).all())
            print(f"   20 flips in a {region}: the REAL library changed {100 * sum(hit) / 20:.3f}% of values on average "
                  f"and returned normally; script agrees on {agree}/20")
    print("STREAMS MATCH" if ok else "STREAMS DIFFER: do not make claims about cuSZp yet, send this output back")


def selftest(a):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", torch.cuda.get_device_name(0) if dev == "cuda" else "cpu")
    torch.manual_seed(0)
    x = (torch.randn(GROUP * 4) * torch.exp(torch.randn(64)).repeat(GROUP * 4 // 64)).to(dev)
    for mode in ("fixed", "plain"):
        for rel in (1e-2, 1e-3):
            eb = rel * float(x.max() - x.min())
            buf, nb = compress(x, eb, mode)
            y, n = decompress(buf, nb, eb, mode)
            assert n == len(buf) and float((x - y).abs().max()) <= eb * 1.001, "error bound broken"
            y2, _ = decompress(buf, nb, eb, mode, anchors_of(buf, nb))
            assert torch.equal(y, y2), "anchors changed a clean decode"
    print("ok  codec keeps the error bound, and anchors do not change clean data")
    from transformers import LlamaConfig, LlamaForCausalLM
    m = LlamaForCausalLM(LlamaConfig(vocab_size=500, hidden_size=128, intermediate_size=256, num_hidden_layers=4,
                                     num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=512)).to(dev).eval()
    ps = [torch.randint(3, 500, (1, 64)).to(dev) for _ in range(4)]
    for ids in ps:
        g = m.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=8, min_new_tokens=8, do_sample=False,
                       pad_token_id=0, eos_token_id=None)[0, 64:].tolist()
        # generation_config may still ban EOS; compare only when that cannot matter
        d = decode(m, ids, prefill(m, ids), 8)[0]
        assert d == g or 2 in d, "decode differs from generate()"
    print("ok  decoding from a saved KV cache matches generate()")
    a.trials, a.n_prompts, a.new_tokens, a.out = 40, 4, 8, a.out or "selftest.jsonl"
    run(a, model=m, tok=None, plist=ps)
    print("\nSELFTEST PASSED. The model above is random, so its percentages mean nothing.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["selftest", "dump", "run", "summary", "cuda"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--prompts", default="LLMFI/boolq_2shot.jsonl")
    ap.add_argument("--n-prompts", type=int, default=20)
    ap.add_argument("--trials", type=int, default=100, help="trials per target, spread over the prompts")
    ap.add_argument("--targets", nargs="+", default=TARGETS, choices=TARGETS)
    ap.add_argument("--rel", type=float, default=0.01, help="error bound as a share of each tensor's value range")
    ap.add_argument("--anchors", action="store_true", help="store the true offset every 1024 blocks")
    ap.add_argument("--new-tokens", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--tensor", default="K", choices=["K", "V"])
    ap.add_argument("--lib", default="cuSZp/install/lib/libcuSZp.so")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "summary":
        summary(a.files)
    elif a.cmd == "dump":
        a.out = a.out or "kv.npy"; dump(a)
    elif a.cmd == "run":
        a.out = a.out or "runs/run.jsonl"; run(a)
    else:
        {"selftest": selftest, "cuda": cuda}[a.cmd](a)
