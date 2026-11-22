import torch 
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from torch.utils.data import TensorDataset, DataLoader


def generate_dataset(M, D, batch_size, test_size=0.2, scale=1):

    X = np.random.rand(M, D)
    Y = X * X

    indices = np.arange(X.shape[0])
    np.random.shuffle(indices)
    X, Y = X[indices], Y[indices]

    train_length = X.shape[0] - int(test_size * X.shape[0])
    X_train, X_test, Y_train, Y_test = X[:train_length], X[train_length:], Y[:train_length], Y[train_length:]

    X_train, Y_train = torch.from_numpy(X_train), torch.from_numpy(Y_train)
    X_test, Y_test = torch.from_numpy(X_test), torch.from_numpy(Y_test)
    

    assert X.shape == (M, D), f"shape of X is instead {X.shape}"
    assert Y.shape == (M, D)

    assert X_train.shape[0] == Y_train.shape[0]
    assert X_test.shape[0] == Y_test.shape[0]

    plt.scatter(X_test[:,0], Y_test[:,0])
    plt.savefig('simple_dataset.png') 
    plt.clf()

    train_dataset = TensorDataset(X_train.to(torch.float), Y_train.to(torch.float))
    train_dataloader = DataLoader(train_dataset, batch_size, shuffle=True)

    test_dataset = TensorDataset(X_test.to(torch.float), Y_test.to(torch.float))
    test_dataloader = DataLoader(test_dataset, batch_size)

    return train_dataloader, test_dataloader

