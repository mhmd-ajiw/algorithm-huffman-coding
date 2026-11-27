"""
experiment.py - Eksperimen kompresi Huffman Coding.

Contoh penggunaan:
  python experiment.py                              # hanya dataset sintetis
  python experiment.py --data-dir ./corpus          # + berkas nyata (txt, csv, json, py, dst.)
  python experiment.py --data-dir ./corpus --slice  # + potongan berkas nyata per ukuran
  python experiment.py --data-dir ./corpus --ext .txt   # hanya berkas .txt
  python experiment.py --repeats 10 --out hasil.csv

Metrik per dataset:
  ukuran asli/terkompresi, rasio kompresi (CR), penghematan ruang, entropi (H),
  panjang kode rata-rata (L), efisiensi (H/L), waktu build/encode/decode,
  throughput, memori puncak, verifikasi lossless (SHA-256), dan pembanding
  zlib/bz2/lzma.
"""
from __future__ import annotations

import argparse
import bz2
import csv
import hashlib
import lzma
import random
import statistics
import time
import tracemalloc
import zlib
from pathlib import Path

import huffman as h

KB, MB = 1024, 1024 * 1024
SIZES = [1 * KB, 10 * KB, 100 * KB, 1 * MB]

# Frekuensi relatif huruf bahasa Inggris (+ spasi), dipakai untuk teks sintetis
ENGLISH_WEIGHTS = dict(zip(
    " etaoinshrdlcumwfgypbvkjxqz",
    [18.3, 10.2, 7.5, 6.5, 6.2, 5.7, 5.7, 5.3, 5.0, 4.9, 3.5, 3.3, 2.2, 2.3, 2.0,
     1.9, 1.9, 1.6, 1.6, 1.5, 1.3, 0.8, 0.6, 0.1, 0.1, 0.1, 0.1]))


# --------------------------------------------------------------------------
# Pembangkit dataset sintetis (reproducible lewat seed)
# --------------------------------------------------------------------------
def gen_english_like(size: int, rng: random.Random) -> bytes:
    chars, w = zip(*ENGLISH_WEIGHTS.items())
    return "".join(rng.choices(chars, weights=w, k=size)).encode()


def gen_skewed(size: int, rng: random.Random) -> bytes:
    letters = [chr(97 + i) for i in range(26)]
    return "".join(rng.choices(letters, weights=[0.5 ** i for i in range(26)], k=size)).encode()


def gen_csv_numeric(size: int, rng: random.Random) -> bytes:
    rows, total = [], 0
    while total < size:
        row = f"{rng.randint(1, 9999)},{rng.random() * 100:.2f},{rng.randint(0, 1)}\n"
        rows.append(row)
        total += len(row)
    return "".join(rows).encode()[:size]


def gen_log(size: int, rng: random.Random) -> bytes:
    levels = ["INFO", "INFO", "INFO", "WARN", "ERROR"]
    msgs = ["connection established", "request processed", "timeout while reading",
            "cache miss", "user logged in", "disk usage high"]
    rows, total = [], 0
    while total < size:
        row = (f"2025-01-{rng.randint(1, 28):02d} {rng.randint(0, 23):02d}:"
               f"{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d} "
               f"[{rng.choice(levels)}] {rng.choice(msgs)}\n")
        rows.append(row)
        total += len(row)
    return "".join(rows).encode()[:size]


def synthetic_datasets(seed: int):
    rng = random.Random(seed)
    for s in SIZES:                                           # variasi ukuran
        label = f"{s // MB}MB" if s >= MB else f"{s // KB}KB"
        yield "sintetis-ukuran", f"english_like_{label}", gen_english_like(s, rng)
    s = 100 * KB                                              # variasi jenis konten
    yield "sintetis-konten", "skewed_geometric_100KB", gen_skewed(s, rng)
    yield "sintetis-konten", "csv_numeric_100KB", gen_csv_numeric(s, rng)
    yield "sintetis-konten", "log_100KB", gen_log(s, rng)
    yield "kasus-ekstrem", "single_char_100KB", b"a" * s
    yield "kasus-ekstrem", "uniform_random_100KB", rng.randbytes(s)


def real_datasets(data_dir: Path, slice_sizes: bool, exts=None):
    for p in sorted(data_dir.rglob("*")):
        if not p.is_file():
            continue
        if exts and p.suffix.lower() not in exts:
            continue
        data = p.read_bytes()
        if not data:
            continue
        yield f"nyata-{p.suffix.lstrip('.') or 'noext'}", p.name, data
        if slice_sizes:
            for s in SIZES:
                if s < len(data):
                    yield "nyata-ukuran", f"{p.name}[:{s // KB}KB]", data[:s]


# --------------------------------------------------------------------------
# Pengukuran
# --------------------------------------------------------------------------
def median_time(fn, repeats: int):
    """Kembalikan (median waktu dalam detik, hasil panggilan terakhir)."""
    times, result = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times), result


def peak_memory_kb(fn) -> float:
    tracemalloc.start()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / KB


def measure(group: str, name: str, data: bytes, repeats: int, baselines: bool) -> dict:
    def build():
        freq = h.build_frequency_table(data)
        codes = h.generate_codes(h.build_huffman_tree(freq))
        return freq, codes

    t_build, (freq, codes) = median_time(build, repeats)
    t_enc, payload = median_time(lambda: h.encode_payload(data, codes), repeats)
    header = h.serialize_header(freq, len(data))
    blob = header + payload
    t_dec, restored = median_time(lambda: h.decompress(blob), repeats)

    n_orig, n_comp = len(data), len(blob)
    H, L = h.entropy(freq), h.average_code_length(freq, codes)
    t_comp = t_build + t_enc

    row = {
        "kelompok": group, "dataset": name,
        "ukuran_asli_B": n_orig, "ukuran_header_B": len(header),
        "ukuran_payload_B": len(payload), "ukuran_terkompresi_B": n_comp,
        "simbol_unik": len(freq),
        "rasio_kompresi": n_orig / n_comp,
        "penghematan_persen": (1 - n_comp / n_orig) * 100,
        "entropi_bit": H, "panjang_kode_rata2_bit": L,
        "efisiensi": H / L if L else 0.0,
        "waktu_build_ms": t_build * 1e3, "waktu_encode_ms": t_enc * 1e3,
        "waktu_kompresi_ms": t_comp * 1e3, "waktu_dekompresi_ms": t_dec * 1e3,
        "throughput_kompresi_MBps": n_orig / MB / t_comp if t_comp else 0.0,
        "memori_kompresi_KB": peak_memory_kb(lambda: h.compress(data)),
        "memori_dekompresi_KB": peak_memory_kb(lambda: h.decompress(blob)),
        "lossless": hashlib.sha256(restored).digest() == hashlib.sha256(data).digest(),
    }

    if baselines:
        r = min(repeats, 3)
        for label, fn in (("zlib", lambda: zlib.compress(data, 9)),
                          ("bz2", lambda: bz2.compress(data, 9)),
                          ("lzma", lambda: lzma.compress(data))):
            t, out = median_time(fn, r)
            row[f"{label}_rasio"] = n_orig / len(out)
            row[f"{label}_waktu_ms"] = t * 1e3
    return row


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Eksperimen Huffman Coding")
    ap.add_argument("--data-dir", type=Path, help="folder berkas uji nyata")
    ap.add_argument("--slice", action="store_true", help="potong berkas nyata per ukuran")
    ap.add_argument("--ext", nargs="*", help="hanya berkas berekstensi ini, mis. --ext .txt .c .html")
    ap.add_argument("--repeats", type=int, default=5, help="jumlah pengulangan waktu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-baseline", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("hasil_eksperimen.csv"))
    args = ap.parse_args()

    datasets = list(synthetic_datasets(args.seed))
    if args.data_dir:
        exts = {e.lower() if e.startswith(".") else "." + e.lower() for e in args.ext} if args.ext else None
        datasets += list(real_datasets(args.data_dir, args.slice, exts))

    rows = []
    hdr = f"{'dataset':32s}{'asli':>9s}{'komp':>9s}{'CR':>7s}{'hemat%':>8s}" \
          f"{'H':>6s}{'L':>6s}{'eff':>6s}{'enc ms':>9s}{'dec ms':>9s}  ok"
    print(hdr, "\n" + "-" * len(hdr))
    for group, name, data in datasets:
        r = measure(group, name, data, args.repeats, not args.no_baseline)
        rows.append(r)
        print(f"{name[:31]:32s}{r['ukuran_asli_B']:9d}{r['ukuran_terkompresi_B']:9d}"
              f"{r['rasio_kompresi']:7.2f}{r['penghematan_persen']:8.1f}"
              f"{r['entropi_bit']:6.2f}{r['panjang_kode_rata2_bit']:6.2f}{r['efisiensi']:6.3f}"
              f"{r['waktu_kompresi_ms']:9.1f}{r['waktu_dekompresi_ms']:9.1f}  "
              f"{'OK' if r['lossless'] else 'GAGAL'}")

    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nHasil lengkap disimpan di {args.out}")


if __name__ == "__main__":
    main()
