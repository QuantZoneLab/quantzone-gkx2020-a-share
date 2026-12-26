import os
from copy import deepcopy
from itertools import product

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import lightgbm as lgb
import numpy as np
import torch
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from torch import nn

SEEDS = (17, 29, 43, 71, 97)


def mse(y, pred):
    return float(np.mean((y-pred)**2))


def mlp(columns):
    layers = []
    for units in (32, 16, 8):
        layers.extend([nn.Linear(columns, units), nn.BatchNorm1d(units), nn.ReLU(), nn.Dropout(.2)])
        columns = units
    return nn.Sequential(*layers, nn.Linear(columns, 1))


def nn3(x, y, vx, vy):
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    def tensor(z):
        return torch.as_tensor(z, device=device, dtype=torch.float32)

    train, target, valid, truth = map(tensor, (x, y, vx, vy))

    def train_one(seed, decay):
        torch.manual_seed(seed)
        model = mlp(x.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=decay)
        best = np.inf
        for epoch in range(1, 101):
            model.train()
            order = torch.randperm(len(x), device=device)
            for idx in order.chunk((len(x)+4095)//4096):
                opt.zero_grad(set_to_none=True)
                loss = (model(train[idx]).ravel()-target[idx]).square().mean()
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                score = (model(valid).ravel()-truth).square().mean().item()
            if score < best:
                best, when, state = score, epoch, deepcopy(model.state_dict())
            elif epoch - when >= 8:
                break
        model.load_state_dict(state)
        return model, when

    def ensemble(members):
        @torch.no_grad()
        def predict(z):
            values = tensor(z)
            return torch.stack([m(values).ravel() for m in members]).mean(0).cpu().numpy()
        return predict

    choices = []
    for decay in (.001, .01):
        nets, epochs = zip(*(train_one(s, decay) for s in SEEDS))
        predict = ensemble(nets)
        choices.append((mse(vy, predict(vx)), predict, dict(weight_decay=decay, epochs=epochs)))
    return min(choices, key=lambda r: r[0])


def fit(name, x, y, vx, vy):
    if name == "NN3":
        return nn3(x, y, vx, vy)
    if name == "LightGBM":
        best = None
        for depth, leaves, lr in product((2, 3, 4), (7, 15), (.02, .05)):
            params = dict(max_depth=depth, num_leaves=leaves, learning_rate=lr)
            model = lgb.LGBMRegressor(**params, n_estimators=600, subsample=.8, subsample_freq=1,
                                      colsample_bytree=.7, min_child_samples=100, random_state=17,
                                      deterministic=True, force_col_wise=True, n_jobs=8, verbosity=-1)
            model.fit(x, y, eval_set=[(vx, vy)], eval_metric="l2",
                      callbacks=[lgb.early_stopping(30, verbose=False)])
            score = mse(vy, model.predict(vx))
            if best is None or score < best[0]:
                best = score, model.predict, dict(params, iterations=model.best_iteration_)
        return best

    x, vx = x.astype(float), vx.astype(float)
    if name == "OLS":
        grid = [LinearRegression()]
    elif name == "Ridge":
        grid = [Ridge(alpha=a, solver="cholesky") for a in np.logspace(0, 6, 13)]
    elif name == "Lasso":
        grid = [Lasso(alpha=a, max_iter=50000, precompute=True, random_state=17)
                for a in np.logspace(-6, -2, 13)]
    else:
        raise ValueError(name)
    best = None
    for estimator in grid:
        estimator.fit(x, y)
        score = mse(vy, estimator.predict(vx))
        if best is None or score < best[0]:
            best = score, estimator.predict, {} if name == "OLS" else dict(alpha=estimator.alpha)
    return best
