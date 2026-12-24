import argparse
import os

import numpy as np
import torch 
from torch import nn

from demos.episode import DEMO_DIR
from policy.dataset import Normalizer, chunk_actions, load_demos
from policy.model import MLPPolicy, save_checkpoint

def split_episodes(demos, val_count, seed):
    #Shuffle whole episodes, then hold the last val_count back for checking
    order = np.random.default_rng(seed).permutation(len(demos))
    train = [demos[i] for i in order[val_count:]]
    val = [demos[i] for i in order[:val_count]]
    return train, val

def to_tensors(demos, normalizer, chunk):
    #Glue episodes into one big (obs, actions) pair of tensors, obs normalized
    obs = np.concatenate([o for o, a in demos])
    actions = np.concatenate([chunk_actions(a, chunk) for o, a in demos])
    return torch.from_numpy(normalizer(obs)), torch.from_numpy(actions)

def train(train_demos, val_demos, epochs=200, batch_size=256, lr=1e-3, seed=0, log_every=20, chunk=1):
    torch.manual_seed(seed)
    normalizer = Normalizer.fit(np.concatenate([o for o, a in train_demos]))
    obs, actions = to_tensors(train_demos, normalizer, chunk)
    val_obs, val_actions = to_tensors(val_demos, normalizer, chunk)

    model = MLPPolicy(obs.shape[1], actions.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(obs))
        total = 0.0
        for start in range(0, len(obs), batch_size):
            batch = order[start:start + batch_size]
            loss = loss_fn(model(obs[batch]), actions[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        train_loss = total / len(obs)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(val_obs), val_actions).item()
        history.append((train_loss, val_loss))
        if log_every and (epoch % log_every == 0 or epoch ==1):
            print(f"epoch {epoch:4d} train loss {train_loss:.4f} val loss {val_loss:.4f}")
    return model, normalizer, history

def main():
    parser = argparse.ArgumentParser(description="Train a behavior-cloning policy on the Lift demos.")
    parser.add_argument("--demos", default=DEMO_DIR, help="folder of episode .npz files")
    parser.add_argument("--out", default="checkpoints/bc_mlp.pt", help="where to save the model")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--val-episodes", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chunk", type=int, default=1, help="how many future actions to predict at once")
    args = parser.parse_args()

    demos = load_demos(args.demos)
    train_demos, val_demos = split_episodes(demos, args.val_episodes, args.seed)
    print(f"{len(train_demos)} training episodes, {len(val_demos)} validation episodes")

    model, normalizer, history = train(train_demos, val_demos, epochs=args.epochs, seed=args.seed,
                                       chunk=args.chunk)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    save_checkpoint(args.out, model, normalizer)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()