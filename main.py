"""Exact sigma(X) for X < 2^62, pure Python, built for speed.

Pipeline: deterministic Miller-Rabin settles primes first; one batch
gcd against the primorial of primes up to 30000 strips every small
prime factor of every composite at once.  Composite remainders go
through staged Pollard p-1 (exponent lcm(1..B), B = 500..10000,
modulo the product of groups of four remainders, so the
exponentiation runs in C), then Pollard-Brent rho modulo the product
of groups of eight remainders: one Python loop iteration advances
the rho sequence for all eight moduli at once, and a batched gcd
reveals whichever factor collided.
"""
from binascii import a2b_base64
from math import gcd, isqrt
from os import listdir

# Tuned configuration: p-1 first (groups of four, B to 10000),
# repack survivors, then Brent rho in groups of eight.
GROUP = 8
BATCH = 64
C_RHO = 3
RHO_BUDGET = 512
PM1_FIRST = True
PM1_GROUP = 4
REPACK = True
PM1_MIN_BITS = 48
THRESH = 30001 ** 2
BASES = (2, 325, 9375, 28178, 450775, 9780504, 1795265022)
PM1_BOUNDS = (500, 1000, 2000, 4000, 7000, 10000)


def _sieve(bound):
    bs = bytearray(b"\x01") * (bound + 1)
    bs[0:2] = b"\x00\x00"
    for i in range(2, int(bound ** 0.5) + 1):
        if bs[i]:
            bs[i * i::i] = b"\x00" * len(bs[i * i::i])
    return [i for i in range(bound + 1) if bs[i]]


def _prod_tree(parts):
    lvl = list(parts)
    while len(lvl) > 1:
        lvl = [lvl[i] * lvl[i + 1] if i + 1 < len(lvl) else lvl[i]
               for i in range(0, len(lvl), 2)]
    return lvl[0] if lvl else 1


# Primorial of primes <= 30000 and staged p-1 exponent ratios
# lcm(1..B) for B in PM1_BOUNDS, embedded as base64 big integers.
PRIMORIAL = int.from_bytes(a2b_base64(
    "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"), "big")
PM1_RATIOS = tuple(int.from_bytes(a2b_base64(s), "big") for s in (
    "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",
))
PRIMES1000 = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307, 311, 313, 317, 331, 337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401, 409, 419, 421, 431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503, 509, 521, 523, 541, 547, 557, 563, 569, 571, 577, 587, 593, 599, 601, 607, 613, 617, 619, 631, 641, 643, 647, 653, 659, 661, 673, 677, 683, 691, 701, 709, 719, 727, 733, 739, 743, 751, 757, 761, 769, 773, 787, 797, 809, 811, 821, 823, 827, 829, 839, 853, 857, 859, 863, 877, 881, 883, 887, 907, 911, 919, 929, 937, 941, 947, 953, 967, 971, 977, 983, 991, 997)


def mr(n, skip_first=False):
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    bases = (2, 7, 61) if n < 4294967296 else BASES
    for a in bases[1:] if skip_first else bases:
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def passes_base2(n):
    d = n - 1
    s = (d & -d).bit_length() - 1
    d >>= s
    x = pow(2, d, n)
    if x == 1 or x == n - 1:
        return True
    for _ in range(s - 1):
        x = x * x % n
        if x == n - 1:
            return True
    return False


def rho_one(n, c=3):
    if n % 2 == 0:
        return 2
    while True:
        y = 2
        r = 1
        g = 1
        ys = y
        x = y
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                q = 1
                for _ in range(min(32, r - k)):
                    y = (y * y + c) % n
                    q = q * (x - y) % n
                g = gcd(q, n)
                k += 32
            r <<= 1
        if g == n:
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = gcd(x - ys, n)
        if g != n:
            return g
        c += 1


def solve_all(vals):
    uniq = list(dict.fromkeys(vals))
    fac = {v: {} for v in uniq}
    work = []
    leftover = []
    big = []
    for v in uniq:
        if v <= 1:
            continue
        if v % 2 == 1 and passes_base2(v) and mr(v, skip_first=True):
            fac[v][v] = 1
        else:
            big.append(v)

    def add_prime(owner, p, mult):
        f = fac[owner]
        f[p] = f.get(p, 0) + mult

    def classify_root(r, mult, owner):
        if r < THRESH or mr(r):
            add_prime(owner, r, mult)
            return
        r2 = isqrt(r)
        if r2 * r2 == r:
            classify_root(r2, 2 * mult, owner)
        else:
            leftover.append([r, mult, owner])

    def classify(m, mult, owner):
        if m == 1:
            return
        if m < THRESH or mr(m):
            add_prime(owner, m, mult)
            return
        r = isqrt(m)
        if r * r == m:
            classify_root(r, 2 * mult, owner)
        else:
            work.append([m, mult, owner])

    def split(item, d):
        m, mult, owner = item
        for part in (d, m // d):
            if part == 1:
                continue
            if part < THRESH or mr(part):
                add_prime(owner, part, mult)
            else:
                r = isqrt(part)
                if r * r == part:
                    classify_root(r, 2 * mult, owner)
                else:
                    leftover.append([part, mult, owner])

    if big:
        n_prod = _prod_tree(big)
        g = gcd(PRIMORIAL % n_prod, n_prod)
        for v in big:
            m = v
            f = fac[v]
            d = gcd(g, v)
            if d > 1:
                dd = d
                for p in PRIMES1000:
                    if dd == 1 or p * p > dd:
                        break
                    if dd % p == 0:
                        e = 0
                        while m % p == 0:
                            m //= p
                            e += 1
                        f[p] = f.get(p, 0) + e
                        dd //= p
                stack = [dd] if dd > 1 else []
                while stack:
                    x = stack.pop()
                    if x == 1:
                        continue
                    if x < 1000000 or mr(x):
                        e = 0
                        while m % x == 0:
                            m //= x
                            e += 1
                        f[x] = f.get(x, 0) + e
                    else:
                        div = rho_one(x)
                        stack.append(div)
                        stack.append(x // div)
            if m > 1:
                classify(m, 1, v)

    def new_state(items):
        n_prod = 1
        for it in items:
            n_prod *= it[0]
        return [list(items), n_prod, 2, 2, 1]

    def drop_solved(st, solved):
        st[0] = [it for it in st[0] if id(it) not in solved]
        if st[0]:
            n_prod = 1
            for it in st[0]:
                n_prod *= it[0]
            st[1] = n_prod
            st[2] %= n_prod
            st[3] %= n_prod
        else:
            st[1] = 1

    def rho_run(st, r_limit=None):
        c = C_RHO
        while st[0]:
            if r_limit is not None and st[4] > r_limit:
                return
            n_prod = st[1]
            r = st[4]
            y = st[2]
            x = y
            st[3] = x
            for _ in range(r):
                y = (y * y + c) % n_prod
            st[2] = y
            k = 0
            while k < r and st[0]:
                ys = y
                take = BATCH if BATCH < r - k else r - k
                q = 1
                for _ in range(take):
                    y = (y * y + c) % n_prod
                    q = q * (x - y) % n_prod
                st[2] = y
                k += take
                g = gcd(q, n_prod)
                if g == 1:
                    continue
                solved = {}
                traps = []
                for it in st[0]:
                    d = gcd(g, it[0])
                    if 1 < d < it[0]:
                        solved[id(it)] = d
                    elif d == it[0]:
                        yy = ys
                        found = None
                        for _ in range(take):
                            yy = (yy * yy + c) % n_prod
                            dd = gcd(x - yy, it[0])
                            if 1 < dd < it[0]:
                                found = dd
                                break
                        if found:
                            solved[id(it)] = found
                        else:
                            traps.append(it)
                for it in traps:
                    solved[id(it)] = rho_one(it[0], c=c + 1)
                if solved:
                    for it in st[0]:
                        if id(it) in solved:
                            split(it, solved[id(it)])
                    drop_solved(st, solved)
                    if not st[0]:
                        return
                    n_prod = st[1]
                    y = st[2]
                    x = st[3]
            st[4] = r << 1

    def pm1_isolate(n, bound):
        parts = []
        for p in _sieve(bound):
            q = p
            while q * p <= bound:
                q *= p
            parts.append((q, p))
        parts.sort(reverse=True)
        for base in (2, 3, 5, 7, 11):
            a = base
            for q, p in parts:
                prev = a
                a = pow(a, q, n)
                d = gcd(a - 1, n)
                if 1 < d < n:
                    return d
                if d == n:
                    aa = prev
                    while True:
                        aa = pow(aa, p, n)
                        dd = gcd(aa - 1, n)
                        if 1 < dd < n:
                            return dd
                        if dd == n or aa == a:
                            break
                    break
        return None

    def pm1_items(items):
        eligible = [it for it in items
                    if it[0].bit_length() >= PM1_MIN_BITS]
        solved_all = set()
        if not eligible:
            return solved_all
        n_prod = 1
        for it in eligible:
            n_prod *= it[0]
        a = 2
        for si, ratio in enumerate(PM1_RATIOS):
            if not eligible:
                break
            a = pow(a, ratio, n_prod)
            g = gcd(a - 1, n_prod)
            if g == 1:
                continue
            solved = {}
            traps = []
            for it in eligible:
                d = gcd(g, it[0])
                if 1 < d < it[0]:
                    solved[id(it)] = d
                elif d == it[0]:
                    dd = pm1_isolate(it[0], PM1_BOUNDS[si])
                    if dd:
                        solved[id(it)] = dd
                    else:
                        traps.append(it)
            if traps:
                eligible = [it for it in eligible if it not in traps]
                if eligible:
                    n_prod = 1
                    for it in eligible:
                        n_prod *= it[0]
                    a %= n_prod
            if solved:
                eligible = [it for it in eligible if id(it) not in solved]
                for it in items:
                    if id(it) in solved:
                        split(it, solved[id(it)])
                solved_all |= set(solved)
                if eligible:
                    n_prod = 1
                    for it in eligible:
                        n_prod *= it[0]
                    a %= n_prod
        return solved_all

    def pm1_all(states):
        if PM1_GROUP:
            pool = [it for st in states for it in st[0]]
            solved = set()
            for i in range(0, len(pool), PM1_GROUP):
                solved |= pm1_items(pool[i:i + PM1_GROUP])
            if solved:
                for st in states:
                    if any(id(it) in solved for it in st[0]):
                        drop_solved(st, solved)
        else:
            for st in states:
                if st[0]:
                    solved = pm1_items(st[0])
                    if solved:
                        drop_solved(st, solved)

    work.sort(key=lambda w: -w[0])
    states = [new_state(work[i:i + GROUP])
              for i in range(0, len(work), GROUP)]
    if PM1_FIRST:
        pm1_all(states)
        if REPACK:
            rest = [it for st in states for it in st[0]]
            rest.sort(key=lambda w: -w[0])
            states = [new_state(rest[i:i + GROUP])
                      for i in range(0, len(rest), GROUP)]
        for st in states:
            if st[0]:
                rho_run(st)
    else:
        for st in states:
            rho_run(st, r_limit=RHO_BUDGET)
        pm1_all(states)
        if REPACK:
            rest = [it for st in states for it in st[0]]
            rest.sort(key=lambda w: -w[0])
            states = [new_state(rest[i:i + GROUP])
                      for i in range(0, len(rest), GROUP)]
        for st in states:
            if st[0]:
                rho_run(st)
    while leftover:
        items = leftover
        leftover = []
        items.sort(key=lambda w: -w[0])
        for i in range(0, len(items), GROUP):
            rho_run(new_state(items[i:i + GROUP]))
    out = {}
    for v in uniq:
        ans = 1
        for p, e in fac[v].items():
            ans *= (p ** (e + 1) - 1) // (p - 1)
        out[v] = ans
    return [out[v] for v in vals]


def main():
    try:
        names = [n for n in listdir("/input") if n.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = sorted(names)[0]
        with open("/input/" + name, "rb") as fh:
            data = fh.read()
    else:
        import sys
        data = sys.stdin.buffer.read()
        name = None
    nums = list(map(int, data.split()))
    if not nums:
        return
    vals = nums[1:1 + nums[0]]
    text = "\n".join(map(str, solve_all(vals))) + "\n"
    if name is not None:
        with open("/output/" + name[:-3] + ".out", "w") as fh:
            fh.write(text)
    else:
        import sys
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
