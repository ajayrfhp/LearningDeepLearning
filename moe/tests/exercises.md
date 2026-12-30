For your PyTorch MoE implementation drills, here are 10 self-contained exercises you can work through in a notebook or on paper.

### Q1. Repeat-Interleave Token Provenance

* **Goal:** Build a 1D provenance vector mapping each flattened `(token, top-k)` routing slot back to its source token index `0..M-1`.
* **Given:** `M = 4`, `K = 2`, `torch.arange(M)` = `tensor([0, 1, 2, 3])`.
* **Task:** Compute `token_mapping` without Python loops.
* **Output properties:** Shape `(8,)`, dtype `int64`, values `[0, 0, 1, 1, 2, 2, 3, 3]`, non-decreasing, every `m` appears `K` times.

### Q2. Aligned Multi-Stream Sorting by Expert ID

* **Goal:** Reorder parallel routing streams so slots assigned to the same expert become contiguous while preserving 1-to-1 alignment across streams.
* **Given:**
* `flat_KI = tensor([2, 0, 1, 0, 2, 1])`
* `flat_G  = tensor([0.2, 0.8, 0.5, 0.3, 0.6, 0.9])`
* `token_mapping = tensor([0, 0, 1, 1, 2, 2])`


* **Task:** Compute `sorted_KI`, `sorted_G`, and `sorted_token_mapping` using a single `argsort` index tensor.
* **Output properties:** All three have shape `(6,)`; `sorted_KI` is `[0, 0, 1, 1, 2, 2]`; for every position `i`, `(sorted_KI[i], sorted_G[i], sorted_token_mapping[i])` still belongs to the same original routing edge.

### Q3. Bucket Counts and Start Offsets

* **Goal:** Compute per-expert assignment counts and inclusive-minus-count start offsets, then broadcast each start offset back to every sorted slot.
* **Given:** `N = 4`, `sorted_KI = tensor([0, 0, 2, 2, 2, 3])` (length `L = 6`).
* **Task:** Compute `counts` `(4,)`, `starts` `(4,)`, and `starts_expanded` `(6,)`.
* **Output properties:** `counts` = `[2, 0, 3, 1]`, `sum(counts) == L`, `starts` = `[0, 2, 2, 5]`, `starts_expanded` = `[0, 0, 2, 2, 2, 5]`; expert `1` has `counts[1] == 0` yet still has a valid entry in `starts`.

### Q4. Within-Expert Rank and Overflow Mask

* **Goal:** Assign each sorted slot its 0-based rank within its target expert bucket and flag which slots fit inside fixed capacity `O`.
* **Given:** `O = 2`, `sorted_KI = tensor([0, 0, 1, 1, 1, 2])`, `starts_expanded = tensor([0, 0, 2, 2, 2, 5])`.
* **Task:** Compute `local_rank` and boolean `keep`.
* **Output properties:** Both have shape `(6,)`; `local_rank` = `[0, 1, 0, 1, 2, 0]`; `keep` = `[True, True, True, True, False, True]`; `keep.sum()` equals the number of surviving slots (`5`).

### Q5. Row-Major Flat Slot Addresses

* **Goal:** Map surviving `(expert, local_rank)` coordinates into 1D indices for an `(N, O)` capacity buffer.
* **Given:** `N = 3`, `O = 2`, `sorted_KI[keep] = tensor([0, 0, 1, 1, 2])`, `local_rank[keep] = tensor([0, 1, 0, 1, 0])`.
* **Task:** Compute `slot_id`.
* **Output properties:** Shape `(5,)`, dtype `int64`, values `[0, 1, 2, 3, 4]`, all strictly `< N * O` (`6`), no duplicates among kept items; `slot_id // O` recovers expert IDs and `slot_id % O` recovers slot ranks.

### Q6. Parallel Scatter Packing With Sentinel Defaults

* **Goal:** Scatter kept token IDs, gate weights, and occupancy bits into flat `(N * O,)` buffers, then reshape to `(N, O)`.
* **Given:** `N = 3`, `O = 2`, `slot_id = tensor([0, 1, 2, 4])`, `kept_tokens = tensor([1, 0, 2, 1])`, `kept_gates = tensor([0.4, 0.7, 0.2, 0.9])`.
* **Task:** Produce `packed_tokens` (`int64`), `packed_gates` (`float32`), and `valid_masks` (`bool`), all shape `(3, 2)`.
* **Output properties:** Seats `(0, 0), (0, 1), (1, 0), (2, 0)` hold the scattered values with `valid_masks == True`; untouched seats `(1, 1)` and `(2, 1)` remain `0`, `0.0`, and `False`.

### Q7. Masked 2D-to-3D Gather

* **Goal:** Materialize per-expert input tensors `(N, O, D_in)` from token matrix `X` while zeroing out unoccupied underflow seats.
* **Given:** `X` of shape `(4, 3)` (`D_in = 3`), `packed_tokens = tensor([[1, 0], [2, 0], [3, 0]])`, `valid_masks = tensor([[True, True], [True, False], [True, False]])`.
* **Task:** Compute `expert_inputs` of shape `(3, 2, 3)`.
* **Output properties:** `expert_inputs[e, s]` equals `X[packed_tokens[e, s]]` when `valid_masks[e, s]` is `True`, and equals all zeros when `valid_masks[e, s]` is `False` (even if `packed_tokens[e, s] == 0`).

### Q8. Batched Expert Projection Without Loops

* **Goal:** Run a two-layer per-expert linear projection (`D_in -> H -> D_out`) across all experts in parallel.
* **Given:** `expert_inputs` `(3, 2, 4)`, `W_down` `(3, 4, 8)`, `W_up` `(3, 8, 2)`.
* **Task:** Compute `raw_out` `(3, 2, 2)` using batched matrix multiplication (`@` or `torch.bmm`).
* **Output properties:** For every expert `e` in `0..2`, `raw_out[e]` equals `(expert_inputs[e] @ W_down[e]) @ W_up[e]`; output dtype matches the compute dtype and preserves the `(N, O, D_out)` layout.

### Q9. Boolean Compaction and `index_add_` Combine

* **Goal:** Accumulate gated 3D expert outputs `(N, O, D_out)` back into token-indexed predictions `(M, D_out)` using only valid slots.
* **Given:** `M = 3`, `D_out = 2`, `YH` `(2, 2, 2)`, `packed_tokens = tensor([[0, 2], [1, 0]])`, `valid_masks = tensor([[True, True], [True, False]])`.
* **Task:** Compute `predictions` `(3, 2)` via `flat_valid` filtering and `index_add_`.
* **Output properties:** `predictions` has shape `(3, 2)`; `predictions[0]` gets `YH[0, 0]` only (not `YH[1, 1]`); `predictions[1]` gets `YH[1, 0]`; `predictions[2]` gets `YH[0, 1]`.

### Q10. Equivalent `scatter_add_` and Sentinel-0 Corruption Audit

* **Goal:** Express the Q9 combine step using `scatter_add_` instead of `index_add_`, then predict the exact corruption caused by omitting `valid_masks`.
* **Given:** Same `M, D_out, YH, packed_tokens, valid_masks` as Q9, where `YH[1, 1] = tensor([9.0, 9.0])`.
* **Task:** Write the expanded-index `scatter_add_` call for the masked values, and compute the delta `predictions_unmasked - predictions_masked`.
* **Output properties:** Masked `scatter_add_` matches `index_add_` bit-for-bit (same dtype/device); `predictions_unmasked - predictions_masked` is `tensor([[9.0, 9.0], [0.0, 0.0], [0.0, 0.0]])`.