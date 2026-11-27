"""test_huffman.py - validasi kebenaran implementasi. Jalankan: python -m unittest -v"""
import random
import unittest

import huffman as h


class TestHuffman(unittest.TestCase):
    def roundtrip(self, data: bytes):
        self.assertEqual(h.decompress(h.compress(data)), data)

    def test_edge_cases(self):
        self.roundtrip(b"")                      # kosong
        self.roundtrip(b"a")                     # satu simbol
        self.roundtrip(b"aaaaaaaaaa")            # satu simbol unik berulang
        self.roundtrip(b"ab")                    # dua simbol
        self.roundtrip(bytes(range(256)))        # seluruh nilai byte

    def test_text_and_unicode(self):
        self.roundtrip("Huffman Coding: kompresi lossless, ñ, é, 日本語".encode("utf-8"))

    def test_random_binary(self):
        rng = random.Random(1)
        self.roundtrip(rng.randbytes(50_000))

    def test_prefix_free(self):
        data = b"abracadabra alakazam"
        codes = list(h.generate_codes(h.build_huffman_tree(h.build_frequency_table(data))).values())
        for i, a in enumerate(codes):
            for j, b in enumerate(codes):
                if i != j:
                    self.assertFalse(b.startswith(a), f"{a} adalah prefiks {b}")

    def test_optimal_cost_known_example(self):
        # Contoh numerik klasik: a:45 b:13 c:12 d:16 e:9 f:5 -> total 224 bit / 100 simbol
        freq = {ord("a"): 45, ord("b"): 13, ord("c"): 12, ord("d"): 16, ord("e"): 9, ord("f"): 5}
        codes = h.generate_codes(h.build_huffman_tree(freq))
        self.assertEqual(sum(f * len(codes[s]) for s, f in freq.items()), 224)

    def test_cost_matches_independent_computation(self):
        # Biaya total kode Huffman = jumlah bobot seluruh node internal (dihitung tanpa pohon)
        import heapq
        rng = random.Random(7)
        data = bytes(rng.choices(range(40), weights=range(1, 41), k=20_000))
        freq = h.build_frequency_table(data)
        codes = h.generate_codes(h.build_huffman_tree(freq))
        cost_tree = sum(f * len(codes[s]) for s, f in freq.items())
        q, cost_merge = list(freq.values()), 0
        heapq.heapify(q)
        while len(q) > 1:
            a, b = heapq.heappop(q), heapq.heappop(q)
            cost_merge += a + b
            heapq.heappush(q, a + b)
        self.assertEqual(cost_tree, cost_merge)

    def test_entropy_bounds(self):
        data = b"mississippi river " * 50
        freq = h.build_frequency_table(data)
        codes = h.generate_codes(h.build_huffman_tree(freq))
        H, L = h.entropy(freq), h.average_code_length(freq, codes)
        self.assertLessEqual(H, L + 1e-9)        # H <= L
        self.assertLess(L, H + 1)                # L < H + 1


if __name__ == "__main__":
    unittest.main()
