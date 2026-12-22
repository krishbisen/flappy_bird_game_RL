# Flappy Bird with Deep Q-Learning

A Deep Q-Network (DQN) agent that learns to play Flappy Bird, built with PyTorch and [flappy-bird-gymnasium](https://github.com/markub3327/flappy-bird-gymnasium).

## Demo

![Trained agent playing Flappy Bird](assets/demo.gif)

[Watch the MP4](assets/demo.mp4)

## How it works

- **State:** 180 LIDAR distance readings around the bird
- **Actions:** 2 (do nothing, flap)
- **Network:** 180 → 256 (ReLU) → 2 Q-values
- **Experience replay:** learns from random mini-batches of past transitions
- **Target network:** a separate copy of the network computes the TD targets
- **Exploration:** epsilon-greedy with exponential decay

One optimisation step runs after each episode.

## Project structure

| File | Purpose |
| --- | --- |
| `agent.py` | Training and evaluation loop |
| `dqn.py` | Q-network |
| `experiance_replay.py` | Replay memory |
| `parameters.yaml` | Hyperparameters |

## Setup

```bash
git clone https://github.com/krishbisen/flappy_bird_game_RL.git
cd flappy_bird_game_RL
pip install torch gymnasium flappy-bird-gymnasium pyyaml
```

## Usage

Train (runs until you stop it with `Ctrl+C`):

```bash
python agent.py flappybirdv0 --train
```

Watch the trained agent:

```bash
python agent.py flappybirdv0
```

The best model is saved to `runs/flappybirdv0.pt`. Model files are not included in the repo, so train before running the second command.

## Hyperparameters

| Parameter | Value |
| --- | --- |
| Learning rate (`alpha`) | 0.001 |
| Discount factor (`gamma`) | 0.99 |
| Epsilon (start → min) | 1.0 → 0.05 |
| Epsilon decay per episode | 0.9995 |
| Replay memory size | 100,000 |
| Mini-batch size | 32 |
| Target sync threshold (`network_sync_rate`) | 10 steps |
| Reward cap per episode | 1000 |
