"""Shortest Path Blitz solver.

Reads one case from /input/<id>.in (or argv[1]) and writes the exact
shortest-path answer for every query to /output/<id>.out (or argv[2]).

Strategy: parse the whole file as ints in one pass, build a flat CSR
adjacency, group queries by source (deduplicating repeated pairs), and
run one heapq Dijkstra per distinct source, stopping as soon as every
target asked from that source has been settled. Answers are exact
Python ints; unreachable targets stay -1 and s == t is 0.
"""

import os
import sys
from heapq import heappop, heappush

INF = 1 << 62  # larger than any real distance (<= 25000 * 10**12 < 2**55)


def solve(in_path, out_path):
    with open(in_path, "rb") as f:
        data = f.read()
    a = list(map(int, data.split()))
    n = a[0]
    m = a[1]
    q = a[2]

    # --- build CSR adjacency: edges of node u are a[start[u]:start[u+1]] ---
    start = [0] * (n + 1)
    p = 3
    for _ in range(m):
        start[a[p] + 1] += 1
        p += 3
    for i in range(n):
        start[i + 1] += start[i]
    total = start[n]
    eto = [0] * total
    ew = [0] * total
    cursor = start[:]
    p = 3
    for _ in range(m):
        u = a[p]
        j = cursor[u]
        eto[j] = a[p + 1]
        ew[j] = a[p + 2]
        cursor[u] = j + 1
        p += 3

    # --- group queries by source, dedupe pairs, s == t answered at once ---
    answers = [-1] * q
    by_source = {}
    for i in range(q):
        s = a[p]
        t = a[p + 1]
        p += 2
        if s == t:
            answers[i] = 0
        else:
            d = by_source.get(s)
            if d is None:
                by_source[s] = {t: [i]}
            else:
                lst = d.get(t)
                if lst is None:
                    d[t] = [i]
                else:
                    lst.append(i)

    # --- one Dijkstra per distinct source, early stop on last target ---
    st, et, ew_ = start, eto, ew
    for s, targets in by_source.items():
        dist = [INF] * n
        dist[s] = 0
        heap = [(0, s)]
        remaining = len(targets)
        push = heappush
        pop = heappop
        while heap:
            d, u = pop(heap)
            if d != dist[u]:
                continue
            hit = targets.pop(u, None)
            if hit is not None:
                for qi in hit:
                    answers[qi] = d
                remaining -= 1
                if remaining == 0:
                    break
            lo = st[u]
            hi = st[u + 1]
            for j in range(lo, hi):
                nd = d + ew_[j]
                v = et[j]
                if nd < dist[v]:
                    dist[v] = nd
                    push(heap, (nd, v))

    out = "\n".join(map(str, answers))
    with open(out_path, "w") as f:
        f.write(out)
        f.write("\n")


def main():
    argv = sys.argv
    if len(argv) >= 3:
        solve(argv[1], argv[2])
        return
    in_dir = "/input"
    name = None
    for fn in os.listdir(in_dir):
        if fn.endswith(".in"):
            name = fn[:-3]
            break
    os.makedirs("/output", exist_ok=True)
    solve(os.path.join(in_dir, name + ".in"),
          os.path.join("/output", name + ".out"))


if __name__ == "__main__":
    main()
