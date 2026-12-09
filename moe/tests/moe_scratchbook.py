import torch 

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
