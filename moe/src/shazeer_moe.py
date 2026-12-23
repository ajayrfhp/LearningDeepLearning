import torch 
import torch.nn as nn
import wandb
import math

def to_cuda(obj):
    """Recursively or directly moves tensors or models to the active device."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return obj.to(device)

class NoisyTopKGating(nn.Module):
    def __init__(self, D_in, N, K, noise_penalty=1):
        super(NoisyTopKGating, self).__init__()
        self.norm = torch.nn.LayerNorm(D_in)
        self.W_G = torch.nn.Parameter(torch.randn((D_in, N))/ math.sqrt(D_in))
        self.W_N = torch.nn.Parameter(torch.randn((D_in, N))/ math.sqrt(D_in))
        self.softplus = nn.Softplus()
        self.noise_penalty = noise_penalty

        self.D_in = D_in
        self.N = N 
        self.K = K

        self.register_buffer("loc", torch.tensor(0.0))
        self.register_buffer("scale", torch.tensor(1.0))
        self.gradient_cache = {}

    @property
    def normal_dist(self):
        return torch.distributions.Normal(loc=self.loc, scale=self.scale)

    def forward(self, X:torch.tensor): # (M, D_in)
        X = self.norm(X)
        (M, D_in) = X.shape
        K, N = self.K, self.N

        W_G = X @ self.W_G # (M, D_in) @ (D_in, N) = (M, N)
        W_N = X @ self.W_N

        assert W_G.shape == (M, self.N)
        
        e = self.normal_dist.sample((M, self.N)) 

        H = W_G + self.noise_penalty * e * self.softplus(W_N) # (M, N)
        if H.requires_grad:
            H.register_hook(lambda grad : self.gradient_cache.update({"H_grad" : grad.norm().item()}))
        KV, KI = torch.topk(H, k=self.K, dim=-1) # (M, K)

        assert KI.shape == (M, self.K)
        assert KV.shape == (M, self.K)

        G = nn.Softmax(dim=-1)(KV)

        assert G.shape == (M, K)

        if G.requires_grad:
            G.register_hook(lambda grad : self.gradient_cache.update({"G_grad" : grad.norm().item()}))

        # construct G_N (M, N) from G (M, K) and KI (M, N) where KI are indices. Torch.scatter will help here. 
        G_N = torch.zeros((M, N), dtype=G.dtype, device=G.device)
        G_N = G_N.scatter(dim=1, index=KI, src=G)

        assert G_N.shape == (M, N)

        probs = G_N.mean(dim=(0))

        assert probs.shape == (self.N, )

        threshold_logit = KV[:,-1:]

        assert threshold_logit.shape == (M, 1)

        D = (W_G - threshold_logit) / self.softplus(W_N)
        assert D.shape == (M, self.N)

        D_clamped = torch.nan_to_num(torch.clamp(D, min=-10, max=10), posinf=10.0, neginf=-10.0)

        if D.requires_grad:
            D.register_hook(lambda grad : self.gradient_cache.update({"D_grad" : grad.norm().item()}))

        f = self.normal_dist.cdf(D_clamped).mean(dim=(0))
        assert f.shape == (self.N, )
        if f.requires_grad:
            f.register_hook(lambda grad : self.gradient_cache.update({"F_grad" : grad.norm().item()}))

        aux_loss = torch.sum(f * probs)

        return G, aux_loss, KI     

class ShazeerMOE(nn.Module):
    def __init__(self, D_in, D_out, N, K, H, noise_penalty=1):
        super(ShazeerMOE, self).__init__()
        self.D_in = D_in
        self.D_out = D_out
        self.N = N 
        self.K = K
        self.H = H
        
        self.experts_up = nn.Parameter(torch.randn((N, D_in, H))/ math.sqrt(D_in), requires_grad=True)
        self.experts_down = nn.Parameter(torch.randn((N, H, D_out))/ math.sqrt(H), requires_grad=True)

        self.noisy_gating = NoisyTopKGating(D_in, N, K, noise_penalty)

    def forward(self, X):
        M, D_in = X.shape
        K, N, D_out, H = self.K, self.N, self.D_out, self.H
        G, aux_loss, KI = self.noisy_gating(X)
        
        assert G.shape == (M, K)

        assert KI.shape == (M, K)

        EK_UP = self.experts_up[KI]
        EK_DOWN = self.experts_down[KI]

        # N gets replaced with M, K 

        assert EK_UP.shape == (M, K, D_in, H)
        assert EK_DOWN.shape == (M, K, H, D_out)

        # Expand X to do magic
        XK = X.unsqueeze(dim=1).expand(-1, K, D_in)

        assert XK.shape == (M, K, D_in)

        HEK_UP = (nn.GELU()(((torch.einsum("mkd,mkdh->mkh", XK, EK_UP)))))
        assert HEK_UP.shape == (M, K, H)

        HEK_UP = nn.Dropout1d(0.5)(HEK_UP.permute(0, 2, 1)).permute(0, 2, 1)

        HEK_DOWN = torch.einsum("mkh,mkho->mko", HEK_UP, EK_DOWN)
        assert HEK_DOWN.shape == (M, K, D_out)

        Y = torch.einsum("mko,mk->mo", HEK_DOWN, G)

        expert_counts = torch.bincount(KI.reshape(-1), minlength=self.N).float()
        mean_load = expert_counts.mean()
        std_load = expert_counts.std()
        cv = (std_load / (mean_load + 1e-8)).item()
        
        return Y, aux_loss, cv, expert_counts

class ShazeerMOEV2(nn.Module):
    def __init__(self, D_in, D_out, N, K, H, noise_penalty=1):
        super(ShazeerMOEV2, self).__init__()
        self.D_in = D_in
        self.D_out = D_out
        self.N = N 
        self.K = K
        self.H = H
        
        self.experts_down = nn.Parameter(torch.randn((N, D_in, H))/ math.sqrt(D_in), requires_grad=True)
        self.experts_up = nn.Parameter(torch.randn((N, H, D_out))/ math.sqrt(H), requires_grad=True)


        self.noisy_gating = NoisyTopKGating(D_in, N, K, noise_penalty)

    def forward(self, X):
        M, D_in = X.shape
        K, N, D_out, H = self.K, self.N, self.D_out, self.H
        O = M * K // (N)
        G, aux_loss, KI = self.noisy_gating(X)
        
        assert G.shape == (M, K)

        assert KI.shape == (M, K)
        flat_KI = KI.reshape(-1)
        flat_G = G.reshape(-1)
        assert flat_KI.shape == (M*K, )
        token_mapping = to_cuda(torch.repeat_interleave(torch.arange(M), K))
        assert token_mapping.shape == (M*K, ), f"shape of token_mapping is instead {token_mapping.shape}"

        sorted_KI_index = flat_KI.argsort()


        flat_inputs_per_expert = token_mapping[sorted_KI_index]
        flat_G_per_expert = flat_G[sorted_KI_index]

        inputs_per_expert = flat_inputs_per_expert.reshape(N, -1)
        flat_G_per_expert = flat_G_per_expert.reshape(N,-1)

        predictions = to_cuda(torch.zeros((M, D_out)))
        for i in range(N):
            expert_i_down = self.experts_down[i]
            expert_i_up = self.experts_up[i]
            assert expert_i_down.shape == (D_in, H), f"expert_i_down shape is not {D_in} * {H} instead {expert_i_down.shape}"

            expert_i_selected_tokens = inputs_per_expert[i]
            flat_G_per_expert_i = flat_G_per_expert[i]
            expert_i_selected_tokens_expanded = expert_i_selected_tokens.unsqueeze(-1).expand(-1, D_out)
            assert expert_i_selected_tokens.shape == (O, )
            assert expert_i_selected_tokens_expanded.shape == (O, D_out)

            X_i = X[expert_i_selected_tokens]
            assert X_i.shape == (O, D_in)
            assert flat_G_per_expert_i.shape == (O, )

            YH = nn.GELU()(X_i @ expert_i_down) @ expert_i_up * flat_G_per_expert_i.unsqueeze(-1)

            assert YH.shape == (O, D_out)

            predictions.scatter_add_(dim=0, index=expert_i_selected_tokens_expanded, src=YH)

        assert predictions.shape == (M, D_out)

        return predictions, aux_loss, 0, [0] * N
            
class ShazeerMOEV2(nn.Module):
    def __init__(self, D_in, D_out, N, K, H, noise_penalty=1):
        super(ShazeerMOEV2, self).__init__()
        self.D_in = D_in
        self.D_out = D_out
        self.N = N 
        self.K = K
        self.H = H
        
        self.experts_down = nn.Parameter(torch.randn((N, D_in, H))/ math.sqrt(D_in), requires_grad=True)
        self.experts_up = nn.Parameter(torch.randn((N, H, D_out))/ math.sqrt(H), requires_grad=True)


        self.noisy_gating = NoisyTopKGating(D_in, N, K, noise_penalty)

    def forward(self, X):
        M, D_in = X.shape
        K, N, D_out, H = self.K, self.N, self.D_out, self.H
        O = M * K // (N)
        G, aux_loss, KI = self.noisy_gating(X)
        
        assert G.shape == (M, K)

        assert KI.shape == (M, K)
        flat_KI = KI.reshape(-1)
        flat_G = G.reshape(-1)
        assert flat_KI.shape == (M*K, ) # KI contains tokens an expert needs to process, is flattened.
        token_mapping = to_cuda(torch.repeat_interleave(torch.arange(M), K))
        assert token_mapping.shape == (M*K, ), f"shape of token_mapping is instead {token_mapping.shape}"

        sorted_KI_index = flat_KI.argsort()


        flat_inputs_per_expert = token_mapping[sorted_KI_index]
        flat_G_per_expert = flat_G[sorted_KI_index]

        inputs_per_expert = flat_inputs_per_expert.reshape(N, -1)
        flat_G_per_expert = flat_G_per_expert.reshape(N,-1)

        predictions = to_cuda(torch.zeros((M, D_out)))
        for i in range(N):
            expert_i_down = self.experts_down[i]
            expert_i_up = self.experts_up[i]
            assert expert_i_down.shape == (D_in, H), f"expert_i_down shape is not {D_in} * {H} instead {expert_i_down.shape}"

            expert_i_selected_tokens = inputs_per_expert[i]
            flat_G_per_expert_i = flat_G_per_expert[i]
            expert_i_selected_tokens_expanded = expert_i_selected_tokens.unsqueeze(-1).expand(-1, D_out)
            assert expert_i_selected_tokens.shape == (O, )
            assert expert_i_selected_tokens_expanded.shape == (O, D_out)

            X_i = X[expert_i_selected_tokens]
            assert X_i.shape == (O, D_in)
            assert flat_G_per_expert_i.shape == (O, )

            YH = nn.GELU()(X_i @ expert_i_down) @ expert_i_up * flat_G_per_expert_i.unsqueeze(-1)

            assert YH.shape == (O, D_out)

            predictions.scatter_add_(dim=0, index=expert_i_selected_tokens_expanded, src=YH)

        assert predictions.shape == (M, D_out)

        return predictions, aux_loss, 0, [0] * N

class ShazeerMOEV3(nn.Module):
    def __init__(self, D_in, D_out, N, K, H, noise_penalty=1, capacity_factor=1.0):
        super(ShazeerMOEV3, self).__init__()
        self.D_in = D_in
        self.D_out = D_out
        self.N = N 
        self.K = K
        self.H = H
        self.capacity_factor = capacity_factor
        
        self.experts_down = nn.Parameter(torch.randn((N, D_in, H))/ math.sqrt(D_in), requires_grad=True)
        self.experts_up = nn.Parameter(torch.randn((N, H, D_out))/ math.sqrt(H), requires_grad=True)


        self.noisy_gating = NoisyTopKGating(D_in, N, K, noise_penalty)

    def forward(self, X):
        M, D_in = X.shape
        K, N, D_out, H = self.K, self.N, self.D_out, self.H

        # stage 0 : Router output and capacity budget. 

        O = int((self.capacity_factor * M * K) // (N))
        G, aux_loss, KI = self.noisy_gating(X)
        
        assert G.shape == (M, K)
        assert KI.shape == (M, K)

        # stage 1 : Flatten into (token, slot) pairs
        
        flat_KI = KI.reshape(-1)
        flat_G = G.reshape(-1)
        assert flat_KI.shape == (M*K, )
        token_mapping = to_cuda(torch.repeat_interleave(torch.arange(M), K))
        assert token_mapping.shape == (M*K, ), f"shape of token_mapping is instead {token_mapping.shape}"

        # stage 2 : Group inputs by expert_id
        sorted_KI_index = flat_KI.argsort()
        sorted_token_mapping = token_mapping[sorted_KI_index]
        sorted_G_mapping = flat_G[sorted_KI_index]
        
        # stage 3 : Find expert boundaries.

        counts = torch.bincount(flat_KI, minlength=N)
        ends = torch.cumsum(counts, 0)
        starts = ends - counts

        assert len(starts) == N and len(ends) == N, f"f{starts} and f{ends} are of incorrect length"
 
        # expert[i] will begin with starts[i] and end with ends[i]
        
        # stage 4 : Get inputs per expert
        predictions = to_cuda(torch.zeros((M, D_out)))
        for i in range(N):
            expert_i_down = self.experts_down[i]
            expert_i_up = self.experts_up[i]
            assert expert_i_down.shape == (D_in, H), f"expert_i_down shape is not {D_in} * {H} instead {expert_i_down.shape}"

            inputs_per_expert = sorted_token_mapping[starts[i] : ends[i]]
            flat_G_per_expert = sorted_G_mapping[starts[i] : ends[i]]
            valid_shape = inputs_per_expert.shape[0]
            mask = to_cuda(torch.ones(O))
            if inputs_per_expert.shape[0] <= O:
                inputs_per_expert = nn.functional.pad(inputs_per_expert, (0, O - valid_shape), 0)
                flat_G_per_expert = nn.functional.pad(flat_G_per_expert, (0, O - valid_shape), 0)
                mask[valid_shape:] = 0

            inputs_per_expert = inputs_per_expert[:O]
            flat_G_per_expert = flat_G_per_expert[:O]

            X_i = X[inputs_per_expert]
            assert X_i.shape == (O, D_in)
            assert flat_G_per_expert.shape == (O, )

            YH = nn.GELU()(X_i @ expert_i_down) @ expert_i_up * flat_G_per_expert.unsqueeze(-1)
            valid = mask.bool()

            assert YH.shape == (O, D_out)

            valid_index = inputs_per_expert[valid].unsqueeze(-1).expand(-1, D_out)
            predictions.scatter_add_(dim=0, index=valid_index, src=YH[valid])

        assert predictions.shape == (M, D_out)

        return predictions, aux_loss, 0, [0] * N
            

