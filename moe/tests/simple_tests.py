import torch
import sys, os
import numpy as np
sys.path.append(os.path.dirname(__file__) + "/../src")

from simple_dnn import SimpleDNN
from shazeer_moe import ShazeerMOE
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

def fit_batch(model, train_dataloader, test_dataloader, criterion, D_out, num_epochs=2):
    model = to_cuda(model)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)

    losses = []

    model_summary = summary(model)
    wandb.log({"params" : model_summary.trainable_params})

    optim_step = 0
    for i in range(num_epochs):
        model.train()
        for (X, target_tensor) in train_dataloader:
        
            X = to_cuda(X)
            target_tensor = to_cuda(target_tensor).float()

            optim.zero_grad()
            pred = model.forward(X)

            assert pred.is_floating_point(), "pred is not float"
            assert target_tensor.is_floating_point(), f"target tensor is not float, it is {target_tensor.dtype}"
            
            loss = criterion(pred, target_tensor)
            loss.backward()
            optim.step()
            losses.append(loss.item())
            optim_step += 1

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
            preds = model.forward(X_test)

            assert X_test.shape == Y_test.shape, f"shape of Y_test is {Y_test.shape} but X_test is of {X_test.shape}"
        
            assert preds.shape == (X_test.shape[0], D_out), f"shape of preds {preds.shape}, is not {X_test.shape[0]} * {D_out}"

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

        visualize_x = np.array(visualize_x)
        visualize_y = np.array(visualize_y)
        visualize_preds = np.array(visualize_preds)

        assert visualize_x.shape[0] == visualize_y.shape[0], f"x shape is {visualize_x.shape} but y shape is {visualize_y.shape}"
        assert visualize_x.shape[0] == visualize_preds.shape[0]
        model_name =  {model.__class__.__name__}
        plt.scatter(visualize_x, visualize_y, alpha=0.25, label='gt')
        plt.scatter(visualize_x, visualize_preds, alpha=0.75, label='preds')
        plt.savefig(f'{model_name}_simple_dataset.png') 
        plt.clf()

        if total > 0:
            acc = correct / total 
        wandb.log({f"epoch" : i, f"acc" : acc, f"train_loss" : sum(losses) / len(losses), "test_loss" : sum(test_losses) / len(test_losses), "optim_step" : optim_step})

def fit_simple_model_to_simple_dataset(train_dataloader, test_dataloader):
    H = 128
    simple_DNN = SimpleDNN(D, H, D)
    _ = simple_DNN.forward((torch.ones(2, 2)))
    criterion = torch.nn.MSELoss()

    wandb.init(project=f"simple_dataset", name="simple_simple_dataset", reinit=True)
    wandb.watch(simple_DNN, log="all", log_freq=100)
    fit_batch(simple_DNN, train_dataloader, test_dataloader, criterion, D, num_epochs=25)
    wandb.finish()

def fit_shazeer_model_to_simple_dataset(train_dataloader, test_dataloader):
    H = 5000
    N = 1
    K = 1
    shazeer_moe = ShazeerMOE(D, D, N, K, H, aux_on=False)
    _ = shazeer_moe.forward((torch.ones(2, 2)))
    criterion = torch.nn.MSELoss()
    wandb.init(project=f"simple_dataset", name="shazeer_simple_dataset", reinit=True)
    wandb.watch(shazeer_moe, log="all", log_freq=100)
    fit_batch(shazeer_moe, train_dataloader, test_dataloader, criterion, D, num_epochs=25)
    wandb.finish()


if __name__ == "__main__":
    M = 1000
    D = 2
    batch_size = 100
    train_dataloader, test_dataloader = simple_dataset.generate_dataset(M, D, batch_size, test_size=0.2, scale=1)
    fit_simple_model_to_simple_dataset(train_dataloader, test_dataloader)
    train_dataloader, test_dataloader = simple_dataset.generate_dataset(M, D, batch_size, test_size=0.2, scale=1)
    fit_shazeer_model_to_simple_dataset(train_dataloader, test_dataloader)