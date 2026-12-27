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
    KI = torch.tensor([
        [0, 1], 
        [0, 1], 
        [1, 2]])

    flat_KI = KI.reshape(-1)
    assert flat_KI.shape == (M*K, )
    token_mapping = (torch.repeat_interleave(torch.arange(M), K))
    assert token_mapping.shape == (M*K, ), f"shape of token_mapping is instead {token_mapping.shape}"

    # flat_KI               [0, 1, 0, 1, 1, 2]
    # token_mapping         [0, 0, 1, 1, 2, 2]
    # sorted_KI_INdex       [0, 2, 1, 3, 4, 5]
    # sorted_KI             [0, 0, 1, 1, 1, 2]
    # sorted token_mapping  [0, 1, 0, 1, 2, 2]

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

b()