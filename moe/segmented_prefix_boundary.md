### Problem: Segmented Prefix Boundaries for Bucketed Routing

#### Problem Description
Given a non-decreasing bucket-sorted sequence of assignments across $N$ buckets, determine the exact half-open slice interval $[\text{start}[i], \text{end}[i])$ for every bucket $i \in \{0, 1, \dots, N-1\}$ in $O(N)$ time (after counting) so downstream consumers can index each bucket's contiguous range without scanning or branching per element. Buckets with zero assigned items must produce an empty interval where $\text{start}[i] = \text{end}[i]$.

#### Input Definition
* `sorted_keys`: 1D integer array of length $L$ sorted in non-decreasing order, with values in $\{0, 1, \dots, N-1\}$ (in MoE routing, `sorted_KI` of length $M \cdot K$).
* `N`: Total number of buckets (in MoE routing, number of experts).

#### Output Definition
* `counts`: Integer array of length $N$, where `counts[i]` is the number of occurrences of bucket $i$.
* `starts`: Integer array of length $N$, where `starts[i]` is the inclusive start index of bucket $i$ in `sorted_keys`.
* `ends`: Integer array of length $N$, where `ends[i]` is the exclusive end index of bucket $i$ in `sorted_keys`.

#### Pseudocode
```text
function COMPUTE_BUCKET_BOUNDARIES(sorted_keys, N):
    counts = array_of_zeros(N, dtype=int64)
    for key in sorted_keys:
        counts[key] += 1          // equivalent to torch.bincount(sorted_keys, minlength=N)

    ends = array_of_zeros(N, dtype=int64)
    running_sum = 0
    for i from 0 to N - 1:
        running_sum += counts[i]
        ends[i] = running_sum      // inclusive prefix sum (exclusive slice upper bound)

    starts = array_of_zeros(N, dtype=int64)
    for i from 0 to N - 1:
        starts[i] = ends[i] - counts[i]   // exclusive prefix sum via subtraction

    return counts, starts, ends\