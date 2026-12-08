"""Deterministic Systems-C & Security/Crackme source generator with strictly disjoint train/eval families."""

import argparse
import hashlib
import json
import random
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hexorcist import factory
from hexorcist.grader import Grader
from hexorcist.tasks import Record, Source, Split, read_jsonl, write_jsonl

LICENSE = "CC0-1.0"
ORIGIN = "hexorcist:systems_c:v1"
PRELUDE_STD = "#include <assert.h>\n#include <stdint.h>\n#include <stddef.h>\n"
PRELUDE_MEM = "#include <assert.h>\n#include <stdint.h>\n#include <stddef.h>\n#include <stdlib.h>\n"


def _src(sid: str, prelude: str, function: str, tests: str) -> Source:
    return Source(
        id=f"sysc/{sid}",
        origin=f"{ORIGIN}#{sid}",
        license=LICENSE,
        prelude=prelude,
        function=function,
        tests=tests,
    )


# ---------------------------------------------------------------------------
# TRAIN FAMILIES (never used in held-out showcase)
# ---------------------------------------------------------------------------


def _train_crackme_xor(idx: int, rng: random.Random) -> Source:
    k0, k1, target = rng.randrange(17, 240), rng.randrange(1, 7), rng.randrange(100, 900)
    # Build a valid 4-byte key deterministically
    a, b, c = rng.randrange(33, 90), rng.randrange(33, 90), rng.randrange(33, 90)
    d = ((target - ((a ^ k0) + ((b << k1) & 0xFF) + (c ^ (k0 >> 1)))) & 0xFF) ^ k0
    fn = (
        "int func0(const uint8_t *key, int n) {\n"
        "    if (n != 4) return 0;\n"
        f"    int s = (key[0] ^ {k0}) + (((key[1] << {k1}) & 0xFF)) + (key[2] ^ {k0 >> 1}) + (key[3] ^ {k0});\n"
        f"    return (s & 0xFF) == ({target} & 0xFF);\n"
        "}\n"
    )
    tests = (
        "int main(void) {\n"
        f"    uint8_t good[4] = {{{a}, {b}, {c}, {d}}};\n"
        f"    uint8_t bad[4] = {{{a}, {b}, {c}, {d ^ 1}}};\n"
        "    assert(func0(good, 4) == 1);\n"
        "    assert(func0(bad, 4) == 0);\n"
        "    assert(func0(good, 3) == 0);\n"
        "    return 0;\n"
        "}\n"
    )
    return _src(f"train_crackme_{idx:03d}", PRELUDE_STD, fn, tests)


def _train_fnv_hash(idx: int, rng: random.Random) -> Source:
    basis = rng.choice([2166136261, 0x811C9DC5 ^ (idx + 1) * 131, 0x9E3779B9])
    prime = rng.choice([16777619, 16777633, 16777643])
    fn = (
        "uint32_t func0(const uint8_t *data, size_t n) {\n"
        f"    uint32_t h = {basis}u;\n"
        "    for (size_t i = 0; i < n; i++) {\n"
        "        h ^= (uint32_t)data[i];\n"
        f"        h *= {prime}u;\n"
        "    }\n"
        "    return h;\n"
        "}\n"
    )

    def py_hash(bs: bytes) -> int:
        h = basis & 0xFFFFFFFF
        for byte in bs:
            h = ((h ^ byte) * prime) & 0xFFFFFFFF
        return h

    s1, s2 = b"hexorcist", b"decompile!"
    tests = (
        "int main(void) {\n"
        f'    assert(func0((const uint8_t *)"hexorcist", {len(s1)}) == {py_hash(s1)}u);\n'
        f'    assert(func0((const uint8_t *)"decompile!", {len(s2)}) == {py_hash(s2)}u);\n'
        f'    assert(func0((const uint8_t *)"", 0) == {basis & 0xFFFFFFFF}u);\n'
        "    return 0;\n"
        "}\n"
    )
    return _src(f"train_fnv_{idx:03d}", PRELUDE_STD, fn, tests)


def _train_rle_decode(idx: int, rng: random.Random) -> Source:
    cap = rng.choice([16, 32, 64])
    fn = (
        "int func0(const uint8_t *in, int n, uint8_t *out, int cap) {\n"
        "    int w = 0;\n"
        "    for (int i = 0; i + 1 < n; i += 2) {\n"
        "        int cnt = in[i];\n"
        "        uint8_t val = in[i + 1];\n"
        "        for (int k = 0; k < cnt; k++) {\n"
        "            if (w >= cap) return -1;\n"
        "            out[w++] = val;\n"
        "        }\n"
        "    }\n"
        "    return w;\n"
        "}\n"
    )
    v1, v2 = rng.randrange(1, 120), rng.randrange(1, 120)
    tests = (
        "int main(void) {\n"
        f"    uint8_t src[4] = {{3, {v1}, 2, {v2}}};\n"
        f"    uint8_t dst[{cap}];\n"
        f"    int n = func0(src, 4, dst, {cap});\n"
        "    assert(n == 5);\n"
        f"    assert(dst[0] == {v1} && dst[2] == {v1} && dst[3] == {v2} && dst[4] == {v2});\n"
        "    assert(func0(src, 4, dst, 4) == -1);\n"
        "    return 0;\n"
        "}\n"
    )
    return _src(f"train_rle_{idx:03d}", PRELUDE_STD, fn, tests)


def _train_varint_decode(idx: int, rng: random.Random) -> Source:
    shift_step = 7
    val1 = rng.randrange(128, 16000)
    b0, b1 = (val1 & 0x7F) | 0x80, (val1 >> 7) & 0x7F
    fn = (
        "uint32_t func0(const uint8_t *buf, int n, int *consumed) {\n"
        "    uint32_t acc = 0;\n"
        "    int shift = 0;\n"
        "    for (int i = 0; i < n && shift < 35; i++) {\n"
        "        acc |= (uint32_t)(buf[i] & 0x7Fu) << shift;\n"
        "        if ((buf[i] & 0x80u) == 0) {\n"
        "            *consumed = i + 1;\n"
        "            return acc;\n"
        "        }\n"
        f"        shift += {shift_step};\n"
        "    }\n"
        "    *consumed = -1;\n"
        "    return 0;\n"
        "}\n"
    )
    tests = (
        "int main(void) {\n"
        f"    uint8_t a[2] = {{{b0}, {b1}}};\n"
        "    uint8_t b[1] = {42};\n"
        "    int c = 0;\n"
        f"    assert(func0(a, 2, &c) == {val1}u && c == 2);\n"
        "    assert(func0(b, 1, &c) == 42u && c == 1);\n"
        "    return 0;\n"
        "}\n"
    )
    return _src(f"train_varint_{idx:03d}", PRELUDE_STD, fn, tests)


def _train_bitfield_packet(idx: int, rng: random.Random) -> Source:
    s1 = rng.choice([4, 6, 8])
    s2 = rng.choice([12, 16])
    m1 = (1 << s1) - 1
    m2 = (1 << (s2 - s1)) - 1
    fn = (
        "uint32_t func0(uint32_t hdr) {\n"
        f"    uint32_t ver = hdr & {m1}u;\n"
        f"    uint32_t flags = (hdr >> {s1}) & {m2}u;\n"
        f"    uint32_t len = (hdr >> {s2}) & 0xFFu;\n"
        "    return ver * 3u + flags * 5u + len;\n"
        "}\n"
    )
    h1, h2 = rng.randrange(1, 1 << 24), rng.randrange(1, 1 << 24)

    def py_eval(h: int) -> int:
        return (h & m1) * 3 + ((h >> s1) & m2) * 5 + ((h >> s2) & 0xFF)

    tests = (
        "int main(void) {\n"
        f"    assert(func0({h1}u) == {py_eval(h1)}u);\n"
        f"    assert(func0({h2}u) == {py_eval(h2)}u);\n"
        "    assert(func0(0u) == 0u);\n"
        "    return 0;\n"
        "}\n"
    )
    return _src(f"train_packet_{idx:03d}", PRELUDE_STD, fn, tests)


def _train_ring_buffer(idx: int, rng: random.Random) -> Source:
    cap = rng.choice([4, 8])
    fn = (
        "int func0(const int *ops, int n) {\n"
        f"    int buf[{cap}];\n"
        "    int head = 0, tail = 0, count = 0, sum = 0;\n"
        "    for (int i = 0; i < n; i++) {\n"
        "        if (ops[i] >= 0) {\n"
        f"            if (count < {cap}) {{ buf[tail] = ops[i]; tail = (tail + 1) % {cap}; count++; }}\n"
        "        } else if (count > 0) {\n"
        f"            sum += buf[head]; head = (head + 1) % {cap}; count--;\n"
        "        }\n"
        "    }\n"
        "    return sum;\n"
        "}\n"
    )
    a, b, c = rng.randrange(1, 50), rng.randrange(1, 50), rng.randrange(1, 50)
    tests = (
        "int main(void) {\n"
        f"    int ops[6] = {{{a}, {b}, -1, {c}, -1, -1}};\n"
        f"    assert(func0(ops, 6) == {a + b + c});\n"
        "    int empty[2] = {-1, -1};\n"
        "    assert(func0(empty, 2) == 0);\n"
        "    return 0;\n"
        "}\n"
    )
    return _src(f"train_ringbuf_{idx:03d}", PRELUDE_STD, fn, tests)


def _train_malloc_linked_list(idx: int, rng: random.Random) -> Source:
    mult = rng.randrange(2, 6)
    prelude = PRELUDE_MEM + "typedef struct Node { int val; struct Node *next; } Node;\n"
    fn = (
        "int func0(const int *arr, int n) {\n"
        "    Node *head = NULL;\n"
        "    for (int i = 0; i < n; i++) {\n"
        "        Node *node = (Node *)malloc(sizeof(Node));\n"
        "        if (!node) return -1;\n"
        f"        node->val = arr[i] * {mult};\n"
        "        node->next = head;\n"
        "        head = node;\n"
        "    }\n"
        "    int total = 0, pos = 1;\n"
        "    while (head) {\n"
        "        total += head->val * pos++;\n"
        "        Node *tmp = head->next;\n"
        "        free(head);\n"
        "        head = tmp;\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    a, b, c = rng.randrange(1, 10), rng.randrange(1, 10), rng.randrange(1, 10)
    # Reversed order: c*1 + b*2 + a*3, all * mult
    expected = (c * 1 + b * 2 + a * 3) * mult
    tests = (
        "int main(void) {\n"
        f"    int arr[3] = {{{a}, {b}, {c}}};\n"
        f"    assert(func0(arr, 3) == {expected});\n"
        "    assert(func0(arr, 0) == 0);\n"
        "    return 0;\n"
        "}\n"
    )
    return _src(f"train_llist_{idx:03d}", prelude, fn, tests)


def _train_qsort_structs(idx: int, rng: random.Random) -> Source:
    sign = rng.choice([1, -1])
    prelude = (
        PRELUDE_MEM
        + "typedef struct { int key; int weight; } Item;\n"
        + "static int cmp_item(const void *a, const void *b) {\n"
        + "    const Item *x = (const Item *)a, *y = (const Item *)b;\n"
        + f"    return (x->key - y->key) * ({sign});\n"
        + "}\n"
    )
    fn = (
        "int func0(int *keys, int *weights, int n) {\n"
        "    if (n <= 0) return 0;\n"
        "    Item *items = (Item *)malloc((size_t)n * sizeof(Item));\n"
        "    if (!items) return 0;\n"
        "    for (int i = 0; i < n; i++) { items[i].key = keys[i]; items[i].weight = weights[i]; }\n"
        "    qsort(items, (size_t)n, sizeof(Item), cmp_item);\n"
        "    int res = items[0].weight * 10 + items[n - 1].weight;\n"
        "    free(items);\n"
        "    return res;\n"
        "}\n"
    )
    expected = 3 * 10 + 7 if sign == 1 else 7 * 10 + 3
    tests = (
        "int main(void) {\n"
        "    int k[3] = {20, 5, 40};\n"
        "    int w[3] = {9, 3, 7};\n"
        f"    assert(func0(k, w, 3) == {expected});\n"
        "    assert(func0(k, w, 0) == 0);\n"
        "    return 0;\n"
        "}\n"
    )
    return _src(f"train_qsort_{idx:03d}", prelude, fn, tests)


# ---------------------------------------------------------------------------
# HELD-OUT SHOWCASE FAMILIES (strictly disjoint algorithms from train)
# ---------------------------------------------------------------------------


def _eval_crc32(idx: int, rng: random.Random) -> Source:
    poly = rng.choice([0xEDB88320, 0x82F63B78])
    fn = (
        "uint32_t func0(const uint8_t *data, size_t n) {\n"
        "    uint32_t crc = 0xFFFFFFFFu;\n"
        "    for (size_t i = 0; i < n; i++) {\n"
        "        crc ^= data[i];\n"
        "        for (int b = 0; b < 8; b++) {\n"
        f"            crc = (crc & 1u) ? ((crc >> 1) ^ {poly}u) : (crc >> 1);\n"
        "        }\n"
        "    }\n"
        "    return ~crc;\n"
        "}\n"
    )

    def py_crc(bs: bytes) -> int:
        c = 0xFFFFFFFF
        for byte in bs:
            c ^= byte
            for _ in range(8):
                c = ((c >> 1) ^ poly) if (c & 1) else (c >> 1)
        return (~c) & 0xFFFFFFFF

    tests = (
        "int main(void) {\n"
        f'    assert(func0((const uint8_t *)"123456789", 9) == {py_crc(b"123456789")}u);\n'
        f'    assert(func0((const uint8_t *)"halo", 4) == {py_crc(b"halo")}u);\n'
        f'    assert(func0((const uint8_t *)"", 0) == {py_crc(b"")}u);\n'
        "    return 0;\n"
        "}\n"
    )
    return _src(f"eval_crc32_{idx:03d}", PRELUDE_STD, fn, tests)


def _eval_rc4_stream(idx: int, rng: random.Random) -> Source:
    k0, k1, k2 = rng.randrange(1, 200), rng.randrange(1, 200), rng.randrange(1, 200)
    fn = (
        "uint32_t func0(const uint8_t *key, int klen, const uint8_t *msg, int mlen) {\n"
        "    uint8_t s[16];\n"
        "    for (int i = 0; i < 16; i++) s[i] = (uint8_t)i;\n"
        "    int j = 0;\n"
        "    for (int i = 0; i < 16; i++) {\n"
        "        j = (j + s[i] + key[i % klen]) & 15;\n"
        "        uint8_t t = s[i]; s[i] = s[j]; s[j] = t;\n"
        "    }\n"
        "    uint32_t acc = 0;\n"
        "    int i = 0; j = 0;\n"
        "    for (int m = 0; m < mlen; m++) {\n"
        "        i = (i + 1) & 15;\n"
        "        j = (j + s[i]) & 15;\n"
        "        uint8_t t = s[i]; s[i] = s[j]; s[j] = t;\n"
        "        uint8_t ks = s[(s[i] + s[j]) & 15];\n"
        "        acc = (acc * 31u) + (uint32_t)(msg[m] ^ ks);\n"
        "    }\n"
        "    return acc;\n"
        "}\n"
    )

    def py_rc4(key: list[int], msg: bytes) -> int:
        s = list(range(16))
        j = 0
        for i in range(16):
            j = (j + s[i] + key[i % len(key)]) & 15
            s[i], s[j] = s[j], s[i]
        acc, i, j = 0, 0, 0
        for byte in msg:
            i = (i + 1) & 15
            j = (j + s[i]) & 15
            s[i], s[j] = s[j], s[i]
            ks = s[(s[i] + s[j]) & 15]
            acc = (acc * 31 + (byte ^ ks)) & 0xFFFFFFFF
        return acc

    key = [k0, k1, k2]
    tests = (
        "int main(void) {\n"
        f"    uint8_t key[3] = {{{k0}, {k1}, {k2}}};\n"
        f'    assert(func0(key, 3, (const uint8_t *)"secret", 6) == {py_rc4(key, b"secret")}u);\n'
        f'    assert(func0(key, 3, (const uint8_t *)"abc", 3) == {py_rc4(key, b"abc")}u);\n'
        "    return 0;\n"
        "}\n"
    )
    return _src(f"eval_rc4_{idx:03d}", PRELUDE_STD, fn, tests)


def _eval_stack_vm(idx: int, rng: random.Random) -> Source:
    add_op, sub_op, mul_op = 1, 2, 3
    a, b, c = rng.randrange(2, 15), rng.randrange(2, 15), rng.randrange(2, 10)
    fn = (
        "int func0(const int *code, int n) {\n"
        "    int st[32], sp = 0;\n"
        "    for (int ip = 0; ip < n; ip++) {\n"
        "        int op = code[ip];\n"
        "        if (op == 0 && ip + 1 < n) { st[sp++] = code[++ip]; }\n"
        f"        else if (op == {add_op} && sp >= 2) {{ st[sp - 2] += st[sp - 1]; sp--; }}\n"
        f"        else if (op == {sub_op} && sp >= 2) {{ st[sp - 2] -= st[sp - 1]; sp--; }}\n"
        f"        else if (op == {mul_op} && sp >= 2) {{ st[sp - 2] *= st[sp - 1]; sp--; }}\n"
        "    }\n"
        "    return sp > 0 ? st[sp - 1] : 0;\n"
        "}\n"
    )
    tests = (
        "int main(void) {\n"
        f"    int p1[8] = {{0, {a}, 0, {b}, 1, 0, {c}, 3}};\n"
        f"    assert(func0(p1, 8) == {(a + b) * c});\n"
        f"    int p2[5] = {{0, {a}, 0, {b}, 2}};\n"
        f"    assert(func0(p2, 5) == {a - b});\n"
        "    return 0;\n"
        "}\n"
    )
    return _src(f"eval_vm_{idx:03d}", PRELUDE_STD, fn, tests)


def _eval_ieee754_union(idx: int, rng: random.Random) -> Source:
    shift = rng.choice([23, 24])
    fn = (
        "uint32_t func0(float x) {\n"
        "    union { float f; uint32_t u; } v;\n"
        "    v.f = x;\n"
        f"    uint32_t exp = (v.u >> {shift}) & 0xFFu;\n"
        "    uint32_t sign = (v.u >> 31) & 1u;\n"
        "    return (sign << 8) | exp;\n"
        "}\n"
    )
    tests = (
        "int main(void) {\n"
        f"    assert(func0(1.0f) == {(0x3F800000 >> shift) & 0xFF}u);\n"
        f"    assert(func0(-2.0f) == {((1 << 8) | ((0xC0000000 >> shift) & 0xFF))}u);\n"
        "    assert(func0(0.0f) == 0u);\n"
        "    return 0;\n"
        "}\n"
    )
    return _src(f"eval_union_{idx:03d}", PRELUDE_STD, fn, tests)


def _eval_ipv4_cidr(idx: int, rng: random.Random) -> Source:
    prefix = rng.choice([8, 16, 24])
    mask = (0xFFFFFFFF << (32 - prefix)) & 0xFFFFFFFF
    fn = (
        "int func0(uint32_t ip, uint32_t net, int prefix) {\n"
        "    if (prefix <= 0 || prefix > 32) return 0;\n"
        "    uint32_t mask = 0xFFFFFFFFu << (32 - prefix);\n"
        "    return (ip & mask) == (net & mask);\n"
        "}\n"
    )
    ip1 = 0xC0A80105
    net1 = ip1 & mask
    tests = (
        "int main(void) {\n"
        f"    assert(func0({ip1}u, {net1}u, {prefix}) == 1);\n"
        f"    assert(func0(0x0A000001u, {net1}u, {prefix}) == 0);\n"
        "    assert(func0(0u, 0u, 0) == 0);\n"
        "    return 0;\n"
        "}\n"
    )
    return _src(f"eval_cidr_{idx:03d}", PRELUDE_STD, fn, tests)


TRAIN_GENERATORS: tuple[Callable[[int, random.Random], Source], ...] = (
    _train_crackme_xor,
    _train_fnv_hash,
    _train_rle_decode,
    _train_varint_decode,
    _train_bitfield_packet,
    _train_ring_buffer,
    _train_malloc_linked_list,
    _train_qsort_structs,
)
EVAL_GENERATORS: tuple[Callable[[int, random.Random], Source], ...] = (
    _eval_crc32,
    _eval_rc4_stream,
    _eval_stack_vm,
    _eval_ieee754_union,
    _eval_ipv4_cidr,
)


def generate_sources(
    *, train_per_family: int = 12, eval_per_family: int = 3, seed: int = 42
) -> dict[Split, list[Source]]:
    """Generate strictly disjoint train and held-out Systems-C sources."""
    rng = random.Random(seed)
    train = [gen(i, rng) for gen in TRAIN_GENERATORS for i in range(train_per_family)]
    dev = [gen(i, rng) for gen in EVAL_GENERATORS for i in range(eval_per_family)]
    return {"train": train, "dev": dev, "release": []}


def build_pack(
    *,
    train_per_family: int = 12,
    eval_per_family: int = 3,
    seed: int = 42,
    workers: int = 8,
    exclude_paths: list[Path] = (),  # type: ignore[assignment]
) -> tuple[list[Record], list[Record], dict[str, object]]:
    """Validate and compile all Systems-C sources through factory.process and decontaminate across splits."""
    by_split = generate_sources(train_per_family=train_per_family, eval_per_family=eval_per_family, seed=seed)
    train_sources, eval_sources = by_split["train"], by_split["dev"]
    c_drops = factory.contamination(train_sources, eval_sources)
    c_drop_ids = {d["id"] for d in c_drops}
    train_sources = [s for s in train_sources if s.id not in c_drop_ids]

    with Grader(factory.TIMEOUT) as grader, ThreadPoolExecutor(workers) as pool:
        t_res = list(pool.map(lambda s: factory.process(grader, s, factory.Plan(seed, 0, "train")), train_sources))
        e_res = list(pool.map(lambda s: factory.process(grader, s, factory.Plan(seed, 0, "dev")), eval_sources))

    train_recs = sorted((r for rs in t_res if not isinstance(rs, str) for r in rs), key=lambda r: r.task.id)
    eval_recs = sorted((r for rs in e_res if not isinstance(rs, str) for r in rs), key=lambda r: r.task.id)
    external_held = [r for p in exclude_paths for r in read_jsonl(p)]
    train_recs, asm_drops = factory.filter_asm_leaks(train_recs, [*eval_recs, *external_held])

    summary: dict[str, object] = {
        "train_sources_kept": len({r.secret.source.id for r in train_recs}),
        "train_records": len(train_recs),
        "eval_sources_kept": len({r.secret.source.id for r in eval_recs}),
        "eval_records": len(eval_recs),
        "c_contamination_drops": len(c_drops),
        "asm_contamination_drops": len(asm_drops),
        "train_rejected": [r for r in t_res if isinstance(r, str)],
        "eval_rejected": [r for r in e_res if isinstance(r, str)],
    }
    return train_recs, eval_recs, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m hexorcist.systems_c")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-per-family", type=int, default=12)
    parser.add_argument("--eval-per-family", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--exclude-asm", nargs="*", type=Path, default=[])
    args = parser.parse_args(argv)

    train_recs, eval_recs, summary = build_pack(
        train_per_family=args.train_per_family,
        eval_per_family=args.eval_per_family,
        seed=args.seed,
        workers=args.workers,
        exclude_paths=args.exclude_asm,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "sysc-train.jsonl", train_recs)
    write_jsonl(args.out / "sysc-eval.jsonl", eval_recs)
    sft_rows = factory.sft_rows(train_recs, dedupe_asm=True)
    (args.out / "sysc-sft.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in sft_rows))
    summary["sysc_sft_rows"] = len(sft_rows)
    summary["sha256"] = hashlib.sha256((args.out / "sysc-eval.jsonl").read_bytes()).hexdigest()
    (args.out / "manifest.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
