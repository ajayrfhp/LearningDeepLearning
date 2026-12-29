import torch 

def a():
    M = 3
    K = 2
    N = 3
    O = M * K // N
    KI = torch.tensor([
        [1, 2], 
        [0, 2], 
        [0, 1]])

    assert KI.shape == (M, K)
    flat_KI = KI.reshape(-1)
    assert flat_KI.shape == (M*K, )
    expert_mapping = torch.repeat_interleave(torch.arange(M), K)
    assert expert_mapping.shape == (M*K, ), f"shape of expert_mapping is instead {expert_mapping.shape}"
    assert torch.equal(expert_mapping, torch.tensor([0, 0, 1, 1, 2, 2])), f"expert_mapping is instead {expert_mapping}"

    sorted_KI_index = flat_KI.argsort()

    assert torch.equal(flat_KI, torch.tensor([1, 2, 0, 2, 0, 1])), f"flat KI is instead {flat_KI}"
    assert torch.equal(sorted_KI_index, torch.tensor([2, 4, 0, 5, 1, 3])), f"sorted_KI is instead {sorted_KI_index}"

    flat_inputs_per_expert = expert_mapping[sorted_KI_index]
    assert torch.equal(flat_inputs_per_expert, torch.tensor([1, 2, 0, 2, 0, 1])), f"flat_inputs_per_expert is instead {flat_inputs_per_expert}"

    inputs_per_expert = flat_inputs_per_expert.reshape(N, O)

    assert inputs_per_expert.shape == (N, O) , f"inputs_per_expert shape is not inputs_per_expert.shape"

def b():
    M = 3
    K = 2
    N = 3
    O = int(M * K // N)
    L = N * O
    KI = torch.tensor([
        [0, 1], # token 0 goes to expert 0, 1 
        [0, 1], # token 1 goes to expert 0, 1 
        [1, 2]])# token 2 goes to expert 1, 2 

    flat_KI = KI.reshape(-1)
    assert flat_KI.shape == (M*K, )
    token_mapping = (torch.repeat_interleave(torch.arange(M), K))
    assert token_mapping.shape == (M*K, ), f"shape of token_mapping is instead {token_mapping.shape}"

    # flat_KI               [0, 1, 0, 1, 1, 2]
    # token_mapping         [0, 0, 1, 1, 2, 2]
    # sorted_KI_Index       [0, 2, 1, 3, 4, 5]
    # sorted_KI             [0, 0, 1, 1, 1, 2]
    # sorted token_mapping  [0, 1, 0, 1, 2, 2]
    # starts_expanded       [0, 0, 2, 2, 2, 5]
    # flat_slots            [0, 1, 2, 3, 4, 5]
    # local_rank            [0, 1, 0, 1, 2, 0]
    # keep                  [1, 1, 1, 1, 0, 1]
    # slot_id               [0, 1, 2, 3, 4]
    # packed_tokens         [0, 1, 0, 1, 0, 2]

    # stage 2 : Group inputs by expert_id
    sorted_KI_index = flat_KI.argsort()
    sorted_KI = flat_KI[sorted_KI_index]
    sorted_token_mapping = token_mapping[sorted_KI_index]

    print(flat_KI)
    print(sorted_KI_index)
    print(token_mapping)

    assert torch.equal(sorted_token_mapping, torch.tensor([0, 1, 0, 1, 2, 2])), \
        f"sorted_token_mapping is instead {sorted_token_mapping}"

    flat_slots = torch.arange(N * O)
    counts = torch.bincount(sorted_KI, minlength=N)
    starts = torch.cumsum(counts, 0) - counts

    # starts                [0, 2, 5]
    assert torch.equal(starts, torch.tensor([0, 2, 5])), \
        f"starts is instead f{starts}"

    starts_expanded = starts[sorted_KI]
    assert torch.equal(starts_expanded, torch.tensor([0, 0, 2, 2, 2, 5])),\
        f"starts_expanded is instead {starts_expanded}"

    flat_slots = torch.arange(L, dtype=sorted_token_mapping.dtype)
    local_rank = flat_slots - starts_expanded
    keep = local_rank < O 
    slot_id = (sorted_KI[keep] * O + local_rank[keep])

    assert torch.equal(slot_id, torch.tensor([0, 1, 2, 3, 4])), \
        f"expert 0 needs to operate 0, 1 slot, 1 needs to operate on slot 2, 3 and expert 2 needs to operate on slot 4"

    packed_tokens = (torch.zeros(N * O, ).to(dtype=sorted_token_mapping.dtype)).scatter_(0, slot_id, sorted_token_mapping[keep])
    assert torch.equal(packed_tokens, torch.tensor([0, 1, 0, 1, 2, 0])),\
        f"packed tokens is instead {packed_tokens}"

def c():
    # X: (M=3, D=2) token embeddings
    X = torch.tensor([
        [10.0, 11.0],  # token 0
        [20.0, 21.0],  # token 1
        [30.0, 31.0],  # token 2
    ])

    # expert_tokens: (N=3, O=2) lookup grid of source row indices in X
    expert_tokens = torch.tensor([
        [0, 1],  # expert 0 seats
        [0, 1],  # expert 1 seats
        [2, 0],  # expert 2 seats (seat (2, 1) is padding)
    ])

    valid_mask = torch.tensor([
        [True,  True],
        [True,  True],
        [True,  False],
    ])

    # Advanced indexing: (M, D) indexed by (N, O) -> (N, O, D)
    expert_inputs = X[expert_tokens]
    assert expert_inputs.shape == (3, 2, 2)

    # Zero out padding seats so sentinel row 0 doesn't leak into bmm
    masked_inputs = expert_inputs * valid_mask.unsqueeze(-1).to(dtype=X.dtype)

    assert torch.equal(masked_inputs[0], torch.tensor([[10.0, 11.0], [20.0, 21.0]]))
    assert torch.equal(masked_inputs[1], torch.tensor([[10.0, 11.0], [20.0, 21.0]]))
    assert torch.equal(masked_inputs[2], torch.tensor([[30.0, 31.0], [0.0,  0.0]]))


c()