"""
huffman.py
Implementasi Huffman Coding (lossless, level byte) berbasis pendekatan greedy.

Alur mengikuti pseudocode pada artikel:
  1. Hitung frekuensi simbol
  2. Bangun Pohon Huffman dengan min-heap (greedy: gabungkan dua node terkecil)
  3. Telusuri pohon -> tabel kode (kiri = "0", kanan = "1")
  4. Encode data -> bitstream -> byte; decode dengan menelusuri pohon

Format berkas terkompresi (big-endian):
  [8 byte] panjang data asli (jumlah simbol)
  [2 byte] jumlah simbol unik (n)
  [n x 5 byte] pasangan (simbol: 1 byte, frekuensi: 4 byte)
  [sisa]  payload bitstream, di-padding "0" hingga kelipatan 8 bit
Padding tidak perlu dicatat karena decoder berhenti setelah panjang asli tercapai.
"""
from __future__ import annotations

import heapq
import math
import struct
from collections import Counter
from dataclasses import dataclass
from typing import Optional

HEADER_FIXED = struct.Struct(">QH")   # panjang asli, jumlah simbol unik
HEADER_ENTRY = struct.Struct(">BI")   # simbol, frekuensi


# --------------------------------------------------------------------------
# Struktur data
# --------------------------------------------------------------------------
@dataclass
class Node:
    weight: int
    symbol: Optional[int] = None
    left: Optional["Node"] = None
    right: Optional["Node"] = None

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None


# --------------------------------------------------------------------------
# Tahap 1-7: frekuensi dan pembentukan Pohon Huffman
# --------------------------------------------------------------------------
def build_frequency_table(data: bytes) -> dict[int, int]:
    """Langkah 1: hitung frekuensi kemunculan tiap simbol (byte)."""
    return dict(Counter(data))


def build_huffman_tree(freq: dict[int, int]) -> Node:
    """
    Langkah 2-7: bangun Pohon Huffman.
    Tie-breaker (urutan sisip) membuat pohon deterministik, sehingga decoder
    dapat membangun ulang pohon yang identik dari tabel frekuensi.
    """
    if not freq:
        raise ValueError("Tabel frekuensi kosong")

    heap = [(w, order, Node(w, symbol=s))
            for order, (s, w) in enumerate(sorted(freq.items()))]
    heapq.heapify(heap)                      # O(n)
    counter = len(heap)

    while len(heap) > 1:                     # n - 1 iterasi
        w1, _, x = heapq.heappop(heap)       # extract-min, O(log n)
        w2, _, y = heapq.heappop(heap)
        z = Node(w1 + w2, left=x, right=y)
        heapq.heappush(heap, (z.weight, counter, z))   # enqueue, O(log n)
        counter += 1

    return heap[0][2]


# --------------------------------------------------------------------------
# Tahap 8-9: tabel kode
# --------------------------------------------------------------------------
def generate_codes(root: Node) -> dict[int, str]:
    """Traverse(root, "") sesuai pseudocode; kasus satu simbol diberi kode "0"."""
    if root.is_leaf:
        return {root.symbol: "0"}

    code_table: dict[int, str] = {}

    def traverse(node: Node, code: str) -> None:
        if node.is_leaf:
            code_table[node.symbol] = code
            return
        traverse(node.left, code + "0")
        traverse(node.right, code + "1")

    traverse(root, "")
    return code_table


# --------------------------------------------------------------------------
# Encoding dan decoding
# --------------------------------------------------------------------------
def serialize_header(freq: dict[int, int], original_len: int) -> bytes:
    parts = [HEADER_FIXED.pack(original_len, len(freq))]
    parts += [HEADER_ENTRY.pack(s, f) for s, f in sorted(freq.items())]
    return b"".join(parts)


def encode_payload(data: bytes, codes: dict[int, str]) -> bytes:
    """Ganti tiap byte dengan kodenya, lalu kemas bitstream menjadi byte."""
    lookup = [codes.get(i, "") for i in range(256)]
    bits = "".join(map(lookup.__getitem__, data))
    bits += "0" * (-len(bits) % 8)
    return int(bits, 2).to_bytes(len(bits) // 8, "big")


def compress(data: bytes) -> bytes:
    if not data:
        return HEADER_FIXED.pack(0, 0)
    freq = build_frequency_table(data)
    codes = generate_codes(build_huffman_tree(freq))
    return serialize_header(freq, len(data)) + encode_payload(data, codes)


def decompress(blob: bytes) -> bytes:
    original_len, n = HEADER_FIXED.unpack_from(blob, 0)
    if original_len == 0:
        return b""

    offset = HEADER_FIXED.size
    freq: dict[int, int] = {}
    for _ in range(n):
        s, f = HEADER_ENTRY.unpack_from(blob, offset)
        freq[s] = f
        offset += HEADER_ENTRY.size

    root = build_huffman_tree(freq)
    if root.is_leaf:                          # hanya satu simbol unik
        return bytes([root.symbol]) * original_len

    payload = blob[offset:]
    bits = bin(int.from_bytes(payload, "big"))[2:].zfill(len(payload) * 8)

    out = bytearray()
    node = root
    for b in bits:
        node = node.right if b == "1" else node.left
        if node.left is None:                 # leaf
            out.append(node.symbol)
            if len(out) == original_len:
                break
            node = root
    return bytes(out)


# --------------------------------------------------------------------------
# Metrik teoretis
# --------------------------------------------------------------------------
def entropy(freq: dict[int, int]) -> float:
    """Entropi Shannon H = -sum(p log2 p), satuan bit/simbol."""
    total = sum(freq.values())
    return max(0.0, -sum((f / total) * math.log2(f / total) for f in freq.values()))


def average_code_length(freq: dict[int, int], codes: dict[int, str]) -> float:
    """L = sum(p_i * l_i), satuan bit/simbol."""
    total = sum(freq.values())
    return sum(f * len(codes[s]) for s, f in freq.items()) / total
