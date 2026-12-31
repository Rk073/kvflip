"""
Pilot: what does ONE flipped bit do to a cuSZp-style compressed stream?
CPU only, needs numpy. Run:  python pilot_cuszp_bitflip.py            (synthetic data)
                             python pilot_cuszp_bitflip.py kv.npy     (your own KV tensor, any shape)

This is a NumPy re-implementation of the 1D f32 "fixed" and "plain" stream layout read from
github.com/szcompressor/cuSZp, src/cuSZp_kernels_1D_f32.cu. It is NOT the CUDA code:
    [1 rate byte per 32-value block] [per non-zero block: 4 sign bytes + 4*rate bit-plane bytes]
    block offset = running (prefix) sum of (4 + 4*rate) over ALL earlier blocks
Reads past the end of the buffer are modelled as zeros; on a GPU they could also crash.
"""
import sys
import numpy as np

B = 32          # values per block, fixed in cuSZp
G = 1024        # blocks per anchor group (our proposed fix, not in cuSZp)


def cost(rate):
    return np.where(rate > 0, 4 + 4 * rate, 0)


def compress(x, eb, mode):
    q = (np.floor(np.abs(x) * (0.5 / eb) + 0.5) * np.sign(x)).astype(np.int64).reshape(-1, B)
    if mode == "plain":
        q = np.diff(q, axis=1, prepend=0)          # delta inside each block
    a = np.abs(q)
    m = a.max(1)
    rate = np.where(m > 0, np.floor(np.log2(np.maximum(m, 1))).astype(int) + 1, 0)
    ofs = np.concatenate([[0], np.cumsum(cost(rate))])
    nb = len(rate)
    buf = np.zeros(nb + ofs[-1], np.uint8)
    buf[:nb] = rate
    for r in np.unique(rate[rate > 0]):
        ix = np.where(rate == r)[0]
        planes = [q[ix] < 0] + [((a[ix] >> i) & 1).astype(bool) for i in range(r)]
        by = np.concatenate([np.packbits(p, axis=1) for p in planes], axis=1)
        buf[(nb + ofs[ix])[:, None] + np.arange(by.shape[1])] = by
    return buf, nb


def decompress(buf, nb, eb, mode, anchors=None):
    rate = buf[:nb].astype(np.int64)
    c = cost(rate)
    ofs = np.concatenate([[0], np.cumsum(c)])[:nb]
    if anchors is not None:                         # restart the running sum at every group
        g = np.arange(nb) // G
        ofs = ofs - ofs[g * G] + anchors[g]
    out = np.zeros((nb, B), np.int64)
    L = len(buf)
    for r in np.unique(rate[rate > 0]):
        ix = np.where(rate == r)[0]
        n = 4 + 4 * min(int(r), 31)
        pos = (nb + ofs[ix])[:, None] + np.arange(n)
        by = np.where(pos < L, buf[np.minimum(pos, L - 1)], 0).astype(np.uint8)
        bits = np.unpackbits(by, axis=1).reshape(len(ix), -1, B).astype(np.int64)
        v = (bits[:, 1:] << np.arange(bits.shape[1] - 1)[None, :, None]).sum(1)
        out[ix] = np.where(bits[:, 0] == 1, -v, v)
    if mode == "plain":
        out = np.cumsum(out, axis=1)
    return (out * (2 * eb)).reshape(-1), int(nb + c.sum())


def main():
    rng = np.random.default_rng(1)
    if len(sys.argv) > 1:
        x = np.load(sys.argv[1], allow_pickle=False).astype(np.float32).ravel()
        x = x[: len(x) // B * B]
        print("data:", sys.argv[1])
    else:
        n = 2 ** 19
        x = (rng.standard_normal((n // 64, 64)) * np.exp(rng.normal(0, .5, 64))).astype(np.float32).ravel()
        print("data: SYNTHETIC Gaussian with per-channel scales (not a real KV cache)")
    N, R = len(x), float(x.max() - x.min())
    print(f"values: {N}\n")
    print("mode   eb/range  ratio_vs_fp16  size_bytes_share | payload hit: median,max bad | rate hit: mean % of tensor bad | caught by size check | rate hit WITH anchors: mean % bad, extra storage")
    for mode in ("fixed", "plain"):
        for rel in (1e-2, 3e-2):
            eb = rel * R
            buf, nb = compress(x, eb, mode)
            clean, size = decompress(buf, nb, eb, mode)
            assert size == len(buf) and np.abs(clean - x).max() <= eb * (1 + 1e-4)   # round trip obeys the bound
            starts = np.concatenate([[0], np.cumsum(cost(buf[:nb].astype(np.int64)))])[:nb][::G]
            pay, rate_bad, caught, anch = [], [], [], []
            for region, lo, hi in (("payload", nb, len(buf)), ("rate", 0, nb)):
                for _ in range(200):
                    b = int(rng.integers(lo * 8, hi * 8))
                    f = buf.copy()
                    f[b // 8] ^= np.uint8(1 << (b % 8))
                    d, s = decompress(f, nb, eb, mode)
                    bad = int((d != clean).sum())
                    if region == "payload":
                        pay.append(bad)
                    else:
                        rate_bad.append(bad)
                        caught.append(s != len(buf))      # free check: decoded size vs the size already stored
                        anch.append(int((decompress(f, nb, eb, mode, starts)[0] != clean).sum()))
            print(f"{mode:6s} {rel:<8g} {2*N/len(buf):>8.2f}x      {nb/len(buf):>8.1%}         |"
                  f" {np.median(pay):.0f}, {max(pay)}  | {np.mean(rate_bad)/N:.1%}  | {sum(caught)}/{len(caught)}  |"
                  f" {np.mean(anch)/N:.2%}, +{4*len(starts)/len(buf):.3%}")


if __name__ == "__main__":
    main()
