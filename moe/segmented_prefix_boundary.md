### Problem: Segmented Prefix Boundaries for Bucketed Routing

#### Problem Description
Given a sorted list of bucket IDs across $N$ buckets, find where each bucket's slice starts and ends so later code can slice it directly without searching. Empty buckets must have an empty range where `start == end`.

#### Input Definition
- `sorted_keys`: 1D integer array of length $L$ in non-decreasing order, with values in `0..N-1` (in MoE routing, `sorted_KI` of length `M * K`).
- `N`: Number of buckets (in MoE routing, number of experts).

#### Output Definition
- `counts`: Length-$N$ array with how many times each bucket appears.
- `starts`: Length-$N$ array with the first index (inclusive) of each bucket's slice in `sorted_keys`.
- `ends`: Length-$N$ array with the stop index (exclusive) of each bucket's slice in `sorted_keys`.

#### Numerical Example
Suppose `N = 4` and `sorted_keys = [0, 1, 1, 3, 3, 3]` (bucket `2` has 0 entries):
- `counts = [1, 2, 0, 3]`
- `ends = [1, 3, 3, 6]`
- `starts = [0, 1, 3, 3]`
- Slices:
  - Bucket `0`: `sorted_keys[0:1] = [0]`
  - Bucket `1`: `sorted_keys[1:3] = [1, 1]`
  - Bucket `2`: `sorted_keys[3:3] = []` (empty)
  - Bucket `3`: `sorted_keys[3:6] = [3, 3, 3]`