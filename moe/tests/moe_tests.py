import torch
import sys, os
import numpy as np
sys.path.append(os.path.dirname(__file__) + "/../src")

from shazeer_moe import NoisyTopKGating, ShazeerMOE, ShazeerMOEV2, ShazeerMOEV3
from reference_moe import ReferenceMoE
from simple_dnn import SimpleDNN
import gmm_dataset
import simple_dataset
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from torchinfo import summary
import wandb 
from torch.utils.data import TensorDataset, DataLoader
import time

def to_cuda(obj):
    """Recursively or directly moves tensors or models to the active device."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return obj.to(device)

def fit_batch(model, train_dataloader, test_dataloader, criterion, D_out, num_epochs=2, a=1, visualize=False, learning_rate=1e-3):
    model = to_cuda(model)
    optim = torch.optim.Adam(model.parameters(), lr=learning_rate)


    optim_step = 0
    for i in range(num_epochs):
        losses = []
        aux_losses = []
        cvs = []
        expert_counts = []
        model.train()
        for (X, target_tensor) in train_dataloader:
        
            X = to_cuda(X)
            target_tensor = to_cuda(target_tensor)

            optim.zero_grad()
            aux_loss, cv, expert_count = to_cuda(torch.tensor(0.0)), 0, [0] * D_out
            if isinstance(model, ShazeerMOE) or isinstance(model, ShazeerMOEV2) or isinstance(model, ShazeerMOEV3):
                pred, aux_loss, cv, expert_count = model.forward(X)
            else:
                pred = model.forward(X)

            assert pred.is_floating_point(), f"pred is not float {pred.dtype}"
            
            loss = criterion(pred, target_tensor) + a * aux_loss
            loss.backward()
            optim.step()
            optim_step += 1

            if isinstance(model, SimpleDNN):
                weight0 = model.net[0].weight
                weightlast = model.net[-1].weight
                # print(f"weight 0 norm {weight0.norm()} gradweight0 norm {weight0.grad.norm()}")
                # print(f"weight last norm {weightlast.norm()} gradweightlast norm {weightlast.grad.norm()}")
            # print(f"loss {loss.item()}")

            if isinstance(model, ShazeerMOE) or isinstance(model, ShazeerMOEV2) or isinstance(model, ShazeerMOEV3):
                expert_up_weight = model.experts_up
                expert_down_weight = model.experts_down
                # print(f"expert weight {expert_weight.norm()} gradexpert norm {expert_weight.grad.norm()}")
                for (k, v) in model.noisy_gating.gradient_cache.items():
                    wandb.log({k : v})

                expert_norm = expert_up_weight.abs().mean(dim=(1, 2)).detach().cpu().numpy()
                assert len(expert_norm) == model.N
                wandb.log({f"expert_norms/expert_up_{i}": val for i, val in enumerate(expert_norm)})

                wandb.log({
                    "metrics/expert_up_norm_std": np.std(expert_norm),
                    "metrics/expert_up_norm_max_min_diff": np.max(expert_norm) - np.min(expert_norm)
                })

            aux_losses.append(a * aux_loss.item())
            losses.append(loss.item())
            cvs.append(cv)
            expert_counts.append(expert_count)

        model.eval()
        correct = 0 
        total = 0
        acc = 0
        
        test_losses = []
        visualize_x = []
        visualize_y = []
        visualize_preds = []
        for (X_test, Y_test) in test_dataloader:
            X_test = to_cuda(X_test)
            Y_test = to_cuda(Y_test)
            model = to_cuda(model)
            if isinstance(model, ShazeerMOE) or isinstance(model, ShazeerMOEV2) or isinstance(model, ShazeerMOEV3):
                preds, _, _, _ = model.forward(X_test)
            else:
                preds = model.forward(X_test)

            assert X_test.shape[0] == Y_test.shape[0], f"shape of Y_test is {Y_test.shape} but X_test is of {X_test.shape}"
        
            assert preds.shape == (X_test.shape[0], D_out), f"shape of preds {preds.shape}, is not {X_test.shape[0]} * {D_out}"

            if visualize:
                visualize_x.extend(X_test.detach().cpu().numpy()[:,0])
                visualize_y.extend(Y_test.detach().cpu().numpy()[:,0])
            visualize_preds.extend(preds.detach().cpu().numpy()[:,0])
            test_loss = criterion(preds, Y_test)
            test_losses.append(test_loss.item())
            
            if isinstance(criterion, torch.nn.CrossEntropyLoss):
                preds = preds.argmax(dim=-1)
                batch_correct = (preds == Y_test).sum()
                correct += batch_correct
                total += X_test.shape[0]

        model_name =  {model.__class__.__name__}
        if visualize:
            visualize_x = np.array(visualize_x)
            visualize_y = np.array(visualize_y)
            visualize_preds = np.array(visualize_preds)

            assert visualize_x.shape[0] == visualize_y.shape[0], f"x shape is {visualize_x.shape} but y shape is {visualize_y.shape}"
            assert visualize_x.shape[0] == visualize_preds.shape[0]

            plt.scatter(visualize_x, visualize_y, alpha=0.25, label='gt')
            plt.scatter(visualize_x, visualize_preds, alpha=0.75, label='preds')
            plt.savefig(f'{model_name}_simple_dataset.png') 
            plt.clf()

        if total > 0:
            acc = correct / total 
        expert_counts = np.array(expert_counts)
        wandb.log({
            f"epoch" : i, 
            f"acc" : acc, 
            f"train_loss" : sum(losses) / len(losses), 
            "test_loss" : sum(test_losses) / len(test_losses), 
            "optim_step" : optim_step, 
            "aux_loss" :  sum(aux_losses) / len(aux_losses),
            "throughput/cv" : sum(cvs) / len(cvs),
            "expert_counts_ht" : wandb.Histogram(expert_counts)})



def test_non_zero_gradient():
    B = 100
    S = 5
    D_in = 2
    D_out = 4
    H = 100
    num_epochs = 50

    N = 4
    K = 3
    M = B * S
    config = {
        "B" : B,
        "H" : H,
        "N" : N,
        "K" : K,
        "num_epochs" : num_epochs
    }
    test_size = 0.8
    batch_size = 100

    moe = ShazeerMOE(D_in=D_in, D_out=N, N=N, K=K, H=H)
    X = torch.randn((M, D_in))
    Y = torch.randn((M, D_out))

    moe = to_cuda(moe)
    X = to_cuda(X)
    Y = to_cuda(Y)

    indices = torch.randperm(X.shape[0])
    X, Y = X[indices], Y[indices]

    train_length = int(test_size * X.shape[0])
    X_train, X_test, Y_train, Y_test = X[:train_length], X[train_length:], Y[:train_length], Y[train_length:]
    train_dataset = TensorDataset(X_train.to(torch.float), Y_train.to(torch.float))
    train_dataloader = DataLoader(train_dataset, batch_size, shuffle=True)

    test_dataset = TensorDataset(X_test.to(torch.float), Y_test.to(torch.float))
    test_dataloader = DataLoader(test_dataset, batch_size)
    criterion = torch.nn.MSELoss()

    model_name = f"non_zero_gradient"
    wandb.init(project=f"moe_benchmark_test", name=model_name, config=config, reinit=True)
    wandb.watch(moe, log="all", log_freq=100)
    fit_batch(moe, train_dataloader, test_dataloader, criterion, D_out=N, num_epochs=num_epochs, a=0)

    # grad should be non zero for W_G, W_N and W_EK

    gradients = {item[0] : item[1].grad for item in moe.named_parameters() if item[1].grad is not None}

    w_g = gradients['noisy_gating.W_G']
    w_n = gradients['noisy_gating.W_N']
    w_e_up = gradients['experts_up']
    w_e_down = gradients['experts_down']

    assert w_g.sum().abs() > 0 and w_n.sum().abs() > 0 and w_e_up.sum().abs() > 0 and w_e_down.sum().abs() > 0

def test_synthetic_overfitting():
    B = 1000
    S = 5
    D_in = 2
    D_out = 2
    H = 5000
    num_epochs = 25

    N = 1
    K = 1
    M = B * S
    config = {
        "B" : B,
        "H" : H,
        "N" : N,
        "K" : K,
        "num_epochs" : num_epochs
    }
    batch_size = 100

    train_dataloader, test_dataloader = simple_dataset.generate_dataset(M, D_in, batch_size, test_size=0.2, scale=1)
    criterion = torch.nn.MSELoss()

    model0 = SimpleDNN(D_in, H, D_out)
    model1 = ShazeerMOE(D_in=D_in, D_out=D_out, N=N, K=K, H=H)
    model2 = ShazeerMOEV2(D_in=D_in, D_out=D_out, N=N, K=K, H=H)
    model3 = ShazeerMOEV3(D_in=D_in, D_out=D_out, N=N, K=K, H=H, capacity_factor=1.25)
    for moe, model_name in [
        # (model0, "SimpleDNN"), 
        # (model1, 'shazeerv1'), 
        # (model2, 'shazeerv2'),
        (model3, 'shazeerv3')]:
        moe = to_cuda(moe)
        _ = moe.forward(to_cuda(torch.ones(2, D_in)))
        wandb.init(project=f"simple_dataset", name=model_name, config=config, reinit=True)
        wandb.watch(moe, log="all", log_freq=100)
        fit_batch(moe, train_dataloader, test_dataloader, criterion, D_out=D_out, num_epochs=num_epochs, a=0, visualize=True)
        wandb.finish()
        # assert torch.allclose(pred[0], expected_gt, atol=0.1), f"{pred} is not f{expected_gt} for {new_inpt}"


def test_gmm_fit():
    B = 10000
    S = 5
    D_in = 2
    D_out = 2
    H = 1000
    num_epochs = 100

    N = 2
    K = 1
    M = B * S
    config = {
        "B" : B,
        "H" : H,
        "N" : N,
        "K" : K,
        "num_epochs" : num_epochs
    }
    train_size = 0.8
    batch_size = 500

    models = [
        #(None, SimpleDNN(D=D_in,N=N, H=100)),
        (0, (ShazeerMOE(D_in=D_in, D_out=N, N=N, K=K, H=H))),
        # (0.1, (ShazeerMOE(D_in=D_in, D_out=N, N=N, K=K, H=H))),
        (10, (ShazeerMOE(D_in=D_in, D_out=N, N=N, K=K, H=H))),
        (1000, (ShazeerMOE(D_in=D_in, D_out=N, N=N, K=K, H=H)))
    ]
    learning_rate = 1e-3

    train_dataloader, test_dataloader = gmm_dataset.generate_dataset(M, D_in, N, batch_size=batch_size, train_size=train_size)
    for a, model in models:    
        criterion = torch.nn.CrossEntropyLoss()
        model_name = f"{model.__class__.__name__}_{a}"
        wandb.init(project=f"moe_benchmark", name=model_name, config=config, reinit=True)
        print(f"Model summary {model.__class__.__name__} {summary(model, input_size=(1, 2))}")
        wandb.watch(model, log="all", log_freq=100)
        fit_batch(model, train_dataloader, test_dataloader, criterion, D_out=N, num_epochs=num_epochs, a=a, learning_rate=learning_rate)
        wandb.finish()

def test_moe_decode():
    """
    With constant sequence length, scaling batch size and visualizing throughput as a function of batch size
    """

    S = 10
    D_in = 2
    D_out = 2
    H = 5000
    num_epochs = 25
    num_repeats = 200

    N = 2
    K = 1
    

    model1 = ShazeerMOE(D_in=D_in, D_out=D_out, N=N, K=K, H=H)
    model2 = ShazeerMOEV2(D_in=D_in, D_out=D_out, N=N, K=K, H=H)
    model3 = ReferenceMoE(D_in=D_in, D_out=D_out, N=N, K=K, H=H)
    model1 = to_cuda(model1)
    model2 = to_cuda(model2)
    model3 = to_cuda(model3)

    for B in [100, 1000, 5000]:
        M = B * S
        config = {
                "B" : B,
                "H" : H,
                "N" : N,
                "K" : K,
                "num_epochs" : num_epochs
            }
        for model in [model1, model2, model3]:
            total_latency = 0
            total_throughput = 0
            model_name = f"{model.__class__.__name__}_{B}"
            model_summary = summary(model, input_size=(M, D_in))
            trainable_params = model_summary.trainable_params
            wandb.init(project="moe_decode_v2", name=model_name, config=config, reinit=True)
            input_batch = to_cuda(torch.randn((M, D_in)))
            for _ in range(num_repeats):
                _ = model(to_cuda(torch.randn(50, D_in))) # warmup
                start_time = torch.cuda.Event(enable_timing=True)
                end_time = torch.cuda.Event(enable_timing=True)

                start_time.record()
                _ = model.forward(input_batch)
                end_time.record()

                torch.cuda.synchronize()
                latency = start_time.elapsed_time(end_time)
                throughput = M / (latency / 1000.0)

                total_latency += latency
                total_throughput += throughput

            total_latency /= num_repeats
            total_throughput /= num_repeats
            wandb.log({
                "throughput" : total_throughput,
                "latency" : total_latency,
                "trainable_params" : trainable_params
            })
            wandb.finish()


if __name__ == "__main__":
    # test_non_zero_gradient()
    test_synthetic_overfitting()
    # test_gmm_fit()
    # test_moe_decode()