### Q1. Repeat Each Token Index `K` Times

* **Transformation:** Turn a 1D vector of token IDs into a flat list where each token index is repeated `K` times in order.
* **Given:** `M = 4`, `K = 2`, input `tensor([0, 1, 2, 3])` of shape `(4,)`.
* **Expected output:** A 1D `int64` vector of shape `(8,)` equal to `[0, 0, 1, 1, 2, 2, 3, 3]`. Each entry tells you which input row of `X` that routing slot came from.

### Q2. Sort Parallel Routing Streams Together by Expert ID

* **Transformation:** Reorder three parallel 1D vectors using the order that sorts `expert_ids` from smallest to largest.
* **Given:**
* `expert_ids` of shape `(6,)`: `[2, 0, 1, 0, 2, 1]`
* `gates` of shape `(6,)`: `[0.2, 0.8, 0.5, 0.3, 0.6, 0.9]`
* `token_ids` of shape `(6,)`: `[0, 0, 1, 1, 2, 2]`


* **Expected output:** Three 1D vectors of shape `(6,)`:
* `sorted_expert_ids`: `[0, 0, 1, 1, 2, 2]`
* `sorted_gates`: `[0.8, 0.3, 0.5, 0.9, 0.2, 0.6]`
* `sorted_token_ids`: `[0, 1, 0, 2, 0, 2]`
* At every index `i`, `(sorted_expert_ids[i], sorted_gates[i], sorted_token_ids[i])` still describes the same original `(token -> expert)` assignment.



### Q3. Count Experts, Find Bucket Starts, and Broadcast Starts

* **Transformation:** Count how many items belong to each expert, compute where each expert's slice begins in the sorted list, and stretch those start positions back out to length `L`.
* **Given:** `N = 4` experts, `sorted_expert_ids` of shape `(6,)` equal to `[0, 0, 2, 2, 2, 3]`.
* **Expected output:**
* `counts` of shape `(4,)`: `[2, 0, 3, 1]` (entry `e` = how many slots chose expert `e`)
* `starts` of shape `(4,)`: `[0, 2, 2, 5]` (entry `e` = first index of expert `e` in `sorted_expert_ids`)
* `starts_per_slot` of shape `(6,)`: `[0, 0, 2, 2, 2, 5]` (entry `i` = start index of `sorted_expert_ids[i]`)



### Q4. Compute Within-Expert Position and Overflow Mask

* **Transformation:** For each entry in the sorted list, compute how far it is from the start of its own expert bucket, then mark which ones fit under a per-expert cap `O`.
* **Given:** Cap `O = 2`, `sorted_expert_ids` `[0, 0, 1, 1, 1, 2]`, `starts_per_slot` `[0, 0, 2, 2, 2, 5]`.
* **Expected output:**
* `slot_rank` of shape `(6,)`: `[0, 1, 0, 1, 2, 0]` (entry `i` = 0th, 1st, 2nd... item for that expert)
* `keep` of shape `(6,)` (`bool`): `[True, True, True, True, False, True]` (`True` where `slot_rank < O`, dropping the 3rd item for expert `1`)



### Q5. Convert `(expert, slot_rank)` Into One Flat Buffer Index

* **Transformation:** Convert surviving `(expert_id, slot_rank)` pairs into single 1D indices for a row-major buffer of `N` rows and `O` columns (`expert_id * O + slot_rank`).
* **Given:** `N = 3`, `O = 2`, kept `expert_ids` `[0, 0, 1, 1, 2]`, kept `slot_rank` `[0, 1, 0, 1, 0]`.
* **Expected output:** A 1D `int64` vector of shape `(5,)` equal to `[0, 1, 2, 3, 4]`. Every value is in `0..5`, and `slot_id // O` gives the row (expert) while `slot_id % O` gives the column (slot).

### Q6. Scatter Kept Values Into Fixed `(N, O)` Buffers

* **Transformation:** Write kept token IDs, gate weights, and `True` flags into pre-zeroed flat buffers of length `N * O`, then reshape each to `(N, O)`.
* **Given:** `N = 3`, `O = 2`, `slot_id = [0, 1, 2, 4]`, `kept_tokens = [1, 0, 2, 1]`, `kept_gates = [0.4, 0.7, 0.2, 0.9]`.
* **Expected output:** Three `(3, 2)` matrices where row `e` is expert `e` and column `s` is slot `s`:
* `packed_tokens` (`int64`): `[[1, 0], [2, 0], [1, 0]]`
* `packed_gates` (`float32`): `[[0.4, 0.7], [0.2, 0.0], [0.9, 0.0]]`
* `valid_masks` (`bool`): `[[True, True], [True, False], [True, False]]`
* Rows `(1, 1)` and `(2, 1)` stay `0` / `0.0` / `False` because no kept item was written there.



### Q7. Build Per-Expert Input Matrices and Zero Empty Slots

* **Transformation:** Look up rows from `X` using `packed_tokens`, then zero out any slot where `valid_masks` is `False`.
* **Given:** `X` of shape `(4, 3)` (4 tokens, 3 features each), `packed_tokens = [[1, 0], [2, 0], [3, 0]]`, `valid_masks = [[True, True], [True, False], [True, False]]`.
* **Expected output:** `expert_inputs` of shape `(3, 2, 3)` (row `e` = expert `e`, col `s` = slot `s`, last dim = feature vector). Entry `[e, s, :]` is `X[packed_tokens[e, s]]` if `valid_masks[e, s]` is `True`, and `[0, 0, 0]` if `False`.

### Q8. Run Separate Linear Projections for Every Expert in Parallel

* **Transformation:** Apply each expert's own two-stage matrix multiply (`D_in -> H -> D_out`) to that expert's `(O, D_in)` block without a Python loop.
* **Given:** `expert_inputs` `(3, 2, 4)`, `W_down` `(3, 4, 8)`, `W_up` `(3, 8, 2)`.
* **Expected output:** `raw_out` of shape `(3, 2, 2)`. For each expert `e` in `0..2`, row `s` of `raw_out[e]` equals `(expert_inputs[e, s] @ W_down[e]) @ W_up[e]`.

### Q9. Sum Only Valid Expert Outputs Back Into Token Rows

* **Transformation:** Flatten `(N, O)` expert outputs to `(N * O, D_out)`, drop entries where `valid_masks` is `False`, and add the remaining rows into `predictions[token_id]`.
* **Given:** `M = 3`, `D_out = 2`, `YH` of shape `(2, 2, 2)`, `packed_tokens = [[0, 2], [1, 0]]`, `valid_masks = [[True, True], [True, False]]`.
* **Expected output:** `predictions` of shape `(3, 2)` (row `m` = final sum for token `m`):
* `predictions[0] = YH[0, 0]` (slot `(1, 1)` is ignored because `valid_masks[1, 1]` is `False`)
* `predictions[1] = YH[1, 0]`
* `predictions[2] = YH[0, 1]`



### Q10. Same Combine With `scatter_add_` and Measure Unmasked Leakage

* **Transformation:** Do Q9 using `scatter_add_` with expanded row indices, then compare against running the same add without filtering out `valid_masks == False`.
* **Given:** Same inputs as Q9, except `YH[1, 1] = [9.0, 9.0]`.
* **Expected output:**
* Masked `scatter_add_` matches Q9 exactly.
* `predictions_unmasked - predictions_masked` has shape `(3, 2)` and equals `[[9.0, 9.0], [0.0, 0.0], [0.0, 0.0]]` because the dummy `0` in `packed_tokens[1, 1]` dumps `[9.0, 9.0]` onto token `0`.