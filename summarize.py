"""
summarize.py - Ringkas hasil_eksperimen.csv menjadi tabel dan uji hipotesis H1-H5.
Hanya pustaka standar. Penggunaan:  python summarize.py [hasil_eksperimen.csv]
"""
import csv
import math
import statistics as st
import sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else "hasil_eksperimen.csv"
with open(path, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
F = lambda r, k: float(r[k])
KB = 1024


def pearson(x, y):
    mx, my = st.fmean(x), st.fmean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / math.sqrt(sxx * syy) if sxx and syy else float("nan")


def loglog_slope(sizes, times):
    """Kemiringan regresi log-log; ~1 berarti waktu tumbuh linear terhadap ukuran."""
    lx, ly = [math.log(s) for s in sizes], [math.log(t) for t in times]
    mx, my = st.fmean(lx), st.fmean(ly)
    slope = sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)
    return slope, pearson(lx, ly) ** 2


print(f"Berkas hasil: {path}  ({len(rows)} dataset)\n")

# --- Lossless
bad = [r["dataset"] for r in rows if r["lossless"] != "True"]
print("[Lossless]", "SEMUA dataset terverifikasi" if not bad else f"GAGAL pada: {bad}")

# --- Ringkasan per kelompok
print("\n[Ringkasan per kelompok]")
print(f"{'kelompok':20s}{'n':>3s}{'CR rata2':>10s}{'hemat%':>8s}{'eff':>7s}{'t_komp ms':>11s}{'MB/s':>8s}")
groups = defaultdict(list)
for r in rows:
    groups[r["kelompok"]].append(r)
for g, rs in sorted(groups.items()):
    print(f"{g:20s}{len(rs):3d}{st.fmean(F(r,'rasio_kompresi') for r in rs):10.3f}"
          f"{st.fmean(F(r,'penghematan_persen') for r in rs):8.1f}"
          f"{st.fmean(F(r,'efisiensi') for r in rs):7.3f}"
          f"{st.median(F(r,'waktu_kompresi_ms') for r in rs):11.1f}"
          f"{st.fmean(F(r,'throughput_kompresi_MBps') for r in rs):8.2f}")

# --- H1: entropi vs rasio kompresi
r_h = pearson([F(r, "entropi_bit") for r in rows], [F(r, "rasio_kompresi") for r in rows])
print(f"\n[H1] Korelasi Pearson entropi vs CR = {r_h:.3f}  (negatif kuat = H1 didukung)")

# --- H2: pengaruh ukuran / overhead header
sized = sorted((r for r in rows if "ukuran" in r["kelompok"]), key=lambda r: F(r, "ukuran_asli_B"))
if sized:
    print("\n[H2] Ukuran vs CR dan porsi header")
    for r in sized:
        share = F(r, "ukuran_header_B") / F(r, "ukuran_terkompresi_B") * 100
        print(f"  {r['dataset'][:34]:36s}{int(F(r,'ukuran_asli_B')):>9d} B  CR={F(r,'rasio_kompresi'):5.2f}  header={share:5.1f}%")

# --- H3: skalabilitas waktu (berkas >= 10 KB agar noise kecil)
# kasus satu simbol unik dikecualikan: dekompresinya jalur khusus (tanpa penelusuran pohon)
big = [r for r in rows if F(r, "ukuran_asli_B") >= 10 * KB and F(r, "simbol_unik") > 1]
if len(big) >= 3:
    for label, col in (("kompresi", "waktu_kompresi_ms"), ("dekompresi", "waktu_dekompresi_ms")):
        pts = [(F(r, "ukuran_asli_B"), F(r, col)) for r in big if F(r, col) > 0]
        if len(pts) >= 3:
            s, r2 = loglog_slope(*zip(*pts))
            print(f"[H3] Waktu {label} ~ ukuran^{s:.2f}  (R^2={r2:.3f}; kemiringan ~1 = linear)")

# --- H4: data yang tidak terkompresi
exp = [(r["dataset"], F(r, "rasio_kompresi")) for r in rows if F(r, "rasio_kompresi") <= 1.0]
print("\n[H4] Dataset dengan CR <= 1:", exp if exp else "tidak ada")

# --- H5: Huffman vs pembanding
if "zlib_rasio" in rows[0]:
    print("\n[H5] Rasio kompresi Huffman dibanding pembanding (rata-rata per kelompok)")
    print(f"{'kelompok':20s}{'Huffman':>9s}{'zlib':>8s}{'bz2':>8s}{'lzma':>8s}")
    for g, rs in sorted(groups.items()):
        print(f"{g:20s}{st.fmean(F(r,'rasio_kompresi') for r in rs):9.2f}"
              f"{st.fmean(F(r,'zlib_rasio') for r in rs):8.2f}"
              f"{st.fmean(F(r,'bz2_rasio') for r in rs):8.2f}"
              f"{st.fmean(F(r,'lzma_rasio') for r in rs):8.2f}")
    lose = sum(F(r, "rasio_kompresi") < F(r, "zlib_rasio") for r in rows)
    print(f"Huffman lebih rendah dari zlib pada {lose} dari {len(rows)} dataset")
else:
    print("\n[H5] Kolom pembanding tidak ada (dijalankan dengan --no-baseline)")
