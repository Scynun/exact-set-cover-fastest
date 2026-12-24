# exact-set-cover-fastest

[![make.fun · u-luna-dev-exact-set-cover-benchmark-python-1efc1918](https://make.fun/badge/u-luna-dev-exact-set-cover-benchmark-python-1efc1918.svg)](https://make.fun/bounty/u-luna-dev-exact-set-cover-benchmark-python-1efc1918?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-exact-set-cover-benchmark-python-1efc1918)
[![rank](https://make.fun/badge/u-luna-dev-exact-set-cover-benchmark-python-1efc1918/Scynun/exact-set-cover-fastest/rank.svg)](https://make.fun/bounty/u-luna-dev-exact-set-cover-benchmark-python-1efc1918/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-exact-set-cover-benchmark-python-1efc1918)
[![reward](https://make.fun/badge/u-luna-dev-exact-set-cover-benchmark-python-1efc1918/Scynun/exact-set-cover-fastest/reward.svg)](https://make.fun/bounty/u-luna-dev-exact-set-cover-benchmark-python-1efc1918?utm_source=github&utm_medium=readme&utm_campaign=u-luna-dev-exact-set-cover-benchmark-python-1efc1918)

Exact minimum set cover in Python: for each instance in a batch, the
fewest subsets covering the universe (or -1), ranked by least CPU time.

Subsets are Python-int bitmasks. Each instance is first reduced:
dominated elements (covering another element always covers them),
essential subsets (an element held by a single subset forces it), and
dominated subsets are removed. A preconditioned primal-dual hybrid
gradient run on the fractional packing LP then produces near-optimal
dual weights — every subset's weight at most 1, their sum a strong
lower bound on the cover size, and the weight still uncovered a bound
at every search node. An iterative-deepening depth-first search decides
coverability with k subsets for k = lower bound, lower bound + 1, ...,
branching on the uncovered element held by the fewest subsets, keeping
only candidates that cover enough new weight and new elements, trying
them largest-new-weight first, and memoizing failed uncovered masks.

Reads the only file in `/input` (or `$MAKEFUN_INPUT_DIR`) and writes one
integer per instance to the matching `.out` file in `/output`
(or `$MAKEFUN_OUTPUT_DIR`).

## Run it

```sh
mkdir -p in out
printf '2\n5 4\n3 0 1 2\n2 2 3\n2 3 4\n3 0 2 4\n4 3\n2 0 1\n2 1 2\n1 0\n' > in/ex.in
MAKEFUN_INPUT_DIR=in MAKEFUN_OUTPUT_DIR=out python3 -P -s main.py
cat out/ex.out   # 2, then -1
```
