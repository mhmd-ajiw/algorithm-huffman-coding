# Huffman Coding: Implementasi dan Eksperimen Kompresi Teks

Kode pendukung artikel *Analisis Efisiensi Algoritma Huffman Coding dalam Kompresi File Teks Berbasis Pendekatan Greedy*.
Implementasi lossless pada level byte, hanya memakai pustaka standar Python 3 (tanpa `pip install`).

## Isi

| Berkas | Fungsi |
|---|---|
| `huffman.py` | Modul inti: frekuensi, Pohon Huffman (min-heap), tabel kode, kompresi, dekompresi, entropi, panjang kode rata-rata |
| `test_huffman.py` | Pengujian kebenaran (kasus tepi, prefix-free, biaya optimal, batas entropi) |
| `experiment.py` | Dataset sintetis, pengukuran metrik, pembanding zlib/bz2/lzma, ekspor CSV |
| `summarize.py` | Rekap hasil CSV dan pengecekan hipotesis H1-H5 |

## Cara menjalankan

```bash
python -m unittest -v                                   # validasi
python experiment.py                                    # dataset sintetis saja
python experiment.py --data-dir ./korpus --ext .txt --slice --repeats 10 --out hasil.csv
python summarize.py hasil.csv
```
## Dataset

- Berkas nyata: Canterbury Corpus (https://corpus.canterbury.ac.nz), diunduh terpisah dan ditaruh di `./korpus`.
- Berkas sintetis dibangkitkan otomatis dengan seed tetap, sehingga hasil dapat direproduksi.
