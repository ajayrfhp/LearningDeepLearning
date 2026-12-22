Since you are building your vectorized `ShazeerMOE` routing pipeline in `LearningDeepLearning`, here is the exact same Stage 0–6 contract with concrete toy values traced through every step so you can verify your indexing invariants by hand before writing code.

### Toy Setup

* `M = 3` tokens (`token_id` in `{0, 1, 2}`), `D_in = 2`, `D_out = 2`
* `K = 2` experts per token $\rightarrow$ `M * K = 6` routing slots
* `N = 2` experts (`expert_id` in `{0, 1}`)
* Capacity `C = 3` slots per expert (shape `(N, C) = (2, 3)`)

---

### Stage 0: Router Output

* **Goal:** Turn 2D token representations into per-token expert selections, routing weights, and load-balance signal.
* **End state:** `KI` `(3, 2)`, `G` `(3, 2)`, `aux_loss` scalar.
* `KI = [[0, 1], [0, 0], [1, 0]]` — row `m` tells which set of `K` experts token `m` gets routed to (e.g., token `1` picks experts `0` and `0`).
* `G = [[0.7, 0.3], [0.6, 0.4], [0.8, 0.2]]` — `G[m, s]` tells the softmax routing weight for token `m`'s `s`-th chosen expert.



### Stage 1: Flatten Into `(token, slot)` Pairs

* **Goal:** Give every `(token, slot)` routing decision its own addressable index so `K > 1` assignments per token do not collide.
* **End state:**
* `flat_KI = [0, 1,  0, 0,  1, 0]` (length 6) — expert ID for entry `p`.
* `flat_G = [0.7, 0.3,  0.6, 0.4,  0.8, 0.2]` (length 6) — weight for entry `p`.
* `token_ids = [0, 0,  1, 1,  2, 2]` (length 6) — original row `m` of `X` for entry `p`.



### Stage 2: Group by Expert ID

* **Goal:** Reorder all routing entries so entries targeting the same expert form a contiguous span.
* **End state** (after sorting by `flat_KI`, permutation `[0, 2, 3, 5, 1, 4]`):
* `sorted_KI = [0, 0, 0, 0,  1, 1]` — non-decreasing expert IDs (`0`s then `1`s).
* `sorted_tokens = [0, 1, 1, 2,  0, 2]` — original rows of `X` in grouped order.
* `sorted_G = [0.7, 0.6, 0.4, 0.2,  0.3, 0.8]` — matching routing weights.



### Stage 3: Compute Expert Boundaries & Capacity Table

* **Goal:** Translate contiguous expert spans into fixed-width capacity slots `C = 3` for uniform `torch.bmm` execution.
* **End state:**
* `counts = [4, 2]` — total assignments routed to expert `0` (`4`) and expert `1` (`2`).
* `starts = [0, 4]` — first index in `sorted_*` for expert `0` (`0`) and expert `1` (`4`).
* `slot_gather_idx` `(2, 3)` (clamped to valid indices `0..5`):
* Row 0 (Expert 0): `[0, 1, 2]` *(index `3` is overflow, dropped)*
* Row 1 (Expert 1): `[4, 5, 5]` *(slot `2` is padding, clamped in-bounds)*


* `valid_mask` `(2, 3)`:
* Row 0 (Expert 0): `[True, True, True]`
* Row 1 (Expert 1): `[True, True, False]`





### Stage 4: Materialize Fixed-Shape Expert Batches

* **Goal:** Assemble uniform 3D expert inputs and weights so all `N` experts can run in one batched matmul without Python loops.
* **End state:**
* `tok_NC` `(2, 3)`: `[[0, 1, 1], [0, 2, 0]]` — row `m` target for each slot (slot `(1, 2)` is masked out).
* `G_NC` `(2, 3)`: `[[0.7, 0.6, 0.4], [0.3, 0.8, 0.0]]` — gate weight per slot (`0.0` on invalid slot `(1, 2)`).
* `X_NC` `(2, 3, 2)`: rows `[X[0], X[1], X[1]]` for expert `0`, and `[X[0], X[2], 0]` for expert `1`.



### Stage 5: Batched Expert Compute (`bmm`)

* **Goal:** Execute up-projection, nonlinearity, down-projection, and gate weighting across all `N` experts simultaneously.
* **End state:** `Y_NC` `(2, 3, 2)` — gate-weighted expert outputs per slot, with `Y_NC[1, 2] = [0.0, 0.0]` so invalid slots carry no signal.

### Stage 6: Scatter-Reduce Back to Token Space

* **Goal:** Aggregate contributions from all kept experts back onto each original token `m`.
* **End state:** `Y` `(3, 2)` — keeping only `valid_mask == True` entries (`tok = [0, 1, 1, 0, 2]`, `Y_valid = [Y_NC[0,0], Y_NC[0,1], Y_NC[0,2], Y_NC[1,0], Y_NC[1,1]]`):
* `Y[0] = Y_NC[0, 0] + Y_NC[1, 0]` (expert `0` slot `0` + expert `1` slot `0`)
* `Y[1] = Y_NC[0, 1] + Y_NC[0, 2]` (both expert `0` slots for token `1`)
* `Y[2] = Y_NC[1, 1]` (expert `1` slot `1`; the dropped `sorted_tokens[3]=2` assignment to expert `0` is visibly absent)