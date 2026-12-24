# Meta-Contract Rule Generator

A reusable specification format for defining boundary rules (shapes, coordinate frames, bounds, and invariants) before or alongside implementations in ML, systems, and algorithms.

## Modes
- **Drill mode (blank `Compute`):** Keep the stage's `Compute Intuition` (the mechanical *why*), and write the concrete ops/indexing from memory.
- **Reference mode (filled `Compute`):** Verify seam alignment, masking, and accumulation order against the intuition.

## Core Rules
1. **Finite by default:** Assume tensors/scalars are finite unless a contract explicitly notes masking, sentinels, or overflow behavior.
2. **Scope variables to their block:** Never reference per-iteration or per-expert names (e.g., `*_i`) outside the loop or stage that defines them.
3. **Explicit coordinate seams:** Name every axis, index range (e.g., `[0, N-1]`), and padding/mask convention at the boundary where data changes shape or meaning.
4. **Separate contract from body:** Keep contracts readable at a glance; put runtime `assert` checks at seams and swap implementations without changing the contract.
5. **Loop-free packing when needed:** When replacing per-item loops with batched compute, state the fixed capacity budget, output slot tensors, and boolean validity mask.

## Generator Prompt Template
- Intuition: `<One sentence on what the algorithm accomplishes and why the data moves that way>`
- Mode: `<drill (blank compute) | reference (filled compute)>`
- Inputs
  - Module params: `<scalars, derived counts, budgets>`
  - Parameters: `<learnable weights/tables with shapes>`
  - Forward input: `<primary input tensor/structure>`
  - Target output: `<output tensor/structure>`
- Stage 1: `<Verb phrase>`
  - Inputs: `<names and shapes>`
  - Compute Intuition: `<Why this transform/indexing works mechanically>`
  - Compute: `<BLANK in drill mode | filled transform in reference mode>`
  - Outputs / Accumulate: `<shapes, bounds, masks>`

---

## Drill Mode Examples (Compute Intentionally Blank)

### 1. ShazeerMOEV3 (Loop-Free Capacity-Capped Routing)
- Intuition: Route each token to `K` experts, cap each expert at `O` slots so stragglers cannot stall a batch, and scatter-add weighted outputs back to original token rows.
- Inputs
  - Module params: `D_in, D_out, N, K, H, capacity_factor`, `M = B * S`, `L = M * K`
  - Parameters: `experts_down (N, D_in, H)`, `experts_up (N, H, D_out)`
  - Forward input: `X (M, D_in)`
  - Target output: `predictions (M, D_out)`
- Route
  - `G, aux_loss, KI = noisy_gating(X)` -> `G (M, K)`, `KI (M, K)` in `[0, N-1]`, `aux_loss` scalar
- Pack slots into fixed capacity
  - Inputs: `G (M, K)`, `KI (M, K)`, `O = int((capacity_factor * M * K) // N)`
  - Compute Intuition: Subtracting each expert's starting offset from global sorted positions turns ragged runs into `0, 1, 2, ...` slot addresses so overflow drops cleanly at `O`.
  - Compute: `______________________`
  - Outputs: `expert_tokens (N, O)`, `expert_gates (N, O)`, `valid_mask (N, O)` bool
- Batched expert compute & accumulate
  - Inputs: `X (M, D_in)`, `expert_tokens (N, O)`, `expert_gates (N, O)`, `valid_mask (N, O)`
  - Compute Intuition: Batched matmuls evaluate all `N` experts in lockstep, while masking before `scatter_add_` prevents dummy padding rows from corrupting token `0`.
  - Compute: `______________________`
  - Accumulate: `predictions (M, D_out)`

### 2. PagedAttention Block Gather
- Intuition: Decouple logical sequence positions from physical KV memory so long contexts avoid contiguous reallocation and internal fragmentation.
- Inputs
  - Module params: `B, H_kv, num_blocks, block_size, max_ctx, D`
  - Parameters: `k_pool (num_blocks, H_kv, block_size, D)`
  - Forward input: `block_table (B, max_blocks)` in `[0, num_blocks-1]`, `context_lens (B,)`
  - Target output: `K_gathered (B, H_kv, max_ctx, D)`, `valid_mask (B, max_ctx)` bool
- Map & gather
  - Inputs: `k_pool`, `block_table`, `context_lens`
  - Compute Intuition: Integer division converts a flat token coordinate into a page-table lookup, and a length comparison turns variable sequence lengths into a uniform mask.
  - Compute: `______________________`
  - Outputs: `K_gathered`, `valid_mask`

### 3. KD-Tree Axis-Aligned Range Query
- Intuition: Skip entire spatial regions whose bounding boxes cannot intersect `[low, high]`, testing individual points only inside surviving leaves.
- Inputs
  - Module params: `N, D, leaf_size`
  - Parameters: `points (N, D)`, `split_dim (M,)`, `split_val (M,)`, `left_child (M,)`, `right_child (M,)`
  - Forward input: `low (D,)`, `high (D,)` with `low <= high`
  - Target output: `matched_indices (R,)` in `[0, N-1]`
- Prune & collect
  - Inputs: tree arrays, `low`, `high`
  - Compute Intuition: A single splitting plane only needs to be crossed if the query box straddles it; otherwise one entire half-space is dead on arrival.
  - Compute: `______________________`
  - Outputs: `matched_indices`

---

## Reference Mode Examples (Compute Filled In)

### 1. ShazeerMOEV3 (Loop-Free Capacity-Capped Routing)
- Intuition: Route each token to `K` experts, cap each expert at `O` slots so stragglers cannot stall a batch, and scatter-add weighted outputs back to original token rows.
- Inputs
  - Module params: `D_in, D_out, N, K, H, capacity_factor`, `M = B * S`, `L = M * K`
  - Parameters: `experts_down (N, D_in, H)`, `experts_up (N, H, D_out)`
  - Forward input: `X (M, D_in)`
  - Target output: `predictions (M, D_out)`
- Route
  - `G, aux_loss, KI = noisy_gating(X)` -> `G (M, K)`, `KI (M, K)` in `[0, N-1]`, `aux_loss` scalar
- Pack slots into fixed capacity
  - Inputs: `G (M, K)`, `KI (M, K)`, `O = int((capacity_factor * M * K) // N)`
  - Compute Intuition: Subtracting each expert's starting offset from global sorted positions turns ragged runs into `0, 1, 2, ...` slot addresses so overflow drops cleanly at `O`.
  - Compute: Flatten `(G, KI, token_ids)`, sort by `flat_KI`, compute `starts = cumsum(bincount(flat_KI)) - counts`, `local_rank = arange(L) - starts[sorted_KI]`, keep `local_rank < O`, scatter into `(N, O)` buffers at `sorted_KI * O + local_rank`
  - Outputs: `expert_tokens (N, O)`, `expert_gates (N, O)`, `valid_mask (N, O)` bool
- Batched expert compute & accumulate
  - Inputs: `X (M, D_in)`, `expert_tokens (N, O)`, `expert_gates (N, O)`, `valid_mask (N, O)`
  - Compute Intuition: Batched matmuls evaluate all `N` experts in lockstep, while masking before `scatter_add_` prevents dummy padding rows from corrupting token `0`.
  - Compute: `XI = X[expert_tokens]`, `YH = bmm(gelu(bmm(XI, experts_down)), experts_up) * expert_gates[..., None]`
  - Accumulate: `scatter_add_` `YH[valid_mask]` into `predictions (M, D_out)` at `expert_tokens[valid_mask]`

### 2. PagedAttention Block Gather
- Intuition: Decouple logical sequence positions from physical KV memory so long contexts avoid contiguous reallocation and internal fragmentation.
- Inputs
  - Module params: `B, H_kv, num_blocks, block_size, max_ctx, D`
  - Parameters: `k_pool (num_blocks, H_kv, block_size, D)`
  - Forward input: `block_table (B, max_blocks)` in `[0, num_blocks-1]`, `context_lens (B,)`
  - Target output: `K_gathered (B, H_kv, max_ctx, D)`, `valid_mask (B, max_ctx)` bool
- Map & gather
  - Inputs: `k_pool`, `block_table`, `context_lens`
  - Compute Intuition: Integer division converts a flat token coordinate into a page-table lookup, and a length comparison turns variable sequence lengths into a uniform mask.
  - Compute: `logical_block = arange(max_ctx) // block_size`, `phys_block = block_table[:, logical_block]`, gather `k_pool[phys_block]` and mask with `arange(max_ctx)[None, :] < context_lens[:, None]`
  - Outputs: `K_gathered`, `valid_mask`

### 3. KD-Tree Axis-Aligned Range Query
- Intuition: Skip entire spatial regions whose bounding boxes cannot intersect `[low, high]`, testing individual points only inside surviving leaves.
- Inputs
  - Module params: `N, D, leaf_size`
  - Parameters: `points (N, D)`, `split_dim (M,)`, `split_val (M,)`, `left_child (M,)`, `right_child (M,)`
  - Forward input: `low (D,)`, `high (D,)` with `low <= high`
  - Target output: `matched_indices (R,)` in `[0, N-1]`
- Prune & collect
  - Inputs: tree arrays, `low`, `high`
  - Compute Intuition: A single splitting plane only needs to be crossed if the query box straddles it; otherwise one entire half-space is dead on arrival.
  - Compute: DFS stack using axis-bound overlap check to prune subtrees; at leaves, emit indices where all `D` coordinates satisfy `low <= p <= high`
  - Outputs: `matched_indices`

### 4. RoPE (Rotary Position Embedding)
- Intuition: Encode relative token distance by rotating 2D feature pairs by position-dependent angles without adding extra parameters.
- Inputs
  - Module params: `B, S, H, D` (even)
  - Parameters: `cos (S, D//2)`, `sin (S, D//2)`
  - Forward input: `X (B, S, H, D)`
  - Target output: `X_rot (B, S, H, D)`
- Rotate pairs
  - Inputs: `X`, `cos`, `sin`
  - Compute Intuition: Pairing adjacent features as `(x, y)` lets a 2D rotation matrix inject phase differences that depend only on `pos_i - pos_j` in dot products.
  - Compute: Split even/odd channels `(x_e, x_o)`, apply `(x_e * cos - x_o * sin, x_e * sin + x_o * cos)`, interleave back to `(B, S, H, D)`
  - Outputs: `X_rot`

### 5. ZeRO-Style Gradient Bucket Reduce-Scatter
- Intuition: Sum gradients across ranks and hand each rank only its own parameter shard so no single device holds a full gradient buffer.
- Inputs
  - Module params: `W, rank`, `bucket_elems`
  - Parameters: `shard_out (bucket_elems // W,)`
  - Forward input: `grad_bucket (bucket_elems,)`
  - Target output: `reduced_shard (bucket_elems // W,)`
- Reduce-scatter
  - Inputs: `grad_bucket`, `W`, `rank`
  - Compute Intuition: Trading full all-reduce bandwidth for shard-scoped reduction keeps peak memory flat with `W` while preserving exact gradient sums.
  - Compute: Partition `grad_bucket` into `W` shards, collective reduce-scatter sum across ranks, optionally divide by `W` for mean
  - Outputs: `reduced_shard`