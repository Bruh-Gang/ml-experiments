# ml-experiments

this is basically my scratch pad. stuff that's too small or too experimental for its own repo but I want to keep track of. I use this a lot when I'm reading a paper and want to actually implement something to make sure I understood it.

## what's in here

**experiments/attention_mechanism.py**
implemented multi-head self-attention from scratch in PyTorch. not using any transformer library — just the raw math. I did this because I kept reading "it's just dot product attention" and wanted to see if I could actually build it. the comments explain the math as I understood it.

**experiments/cartpole_dqn.py**
DQN agent for CartPole-v1. has a replay buffer, epsilon-greedy exploration, and a separate target network. usually solves it (reward > 195 for 100 consecutive episodes) in around 150-250 episodes. nothing fancy but it works and I understand every line.

**experiments/mnist_gan.py**
DCGAN on MNIST. results were... mid. the generated digits look plausible after like 30 epochs but they're blurry. I think the architecture is too small. maybe I'll revisit with a bigger model later. saves sample images every 10 epochs so you can watch the training.

## notes

**notes/transformer_paper_notes.md**
my notes on "Attention Is All You Need" (Vaswani et al. 2017). written while I was reading it, so it's messy. mostly my own questions and things that confused me initially.

## running things

```bash
pip install -r requirements.txt

# attention demo
python experiments/attention_mechanism.py

# train DQN on cartpole
python experiments/cartpole_dqn.py

# train GAN on MNIST (saves images to samples/)
python experiments/mnist_gan.py
```

## stuff I want to add eventually

- PPO implementation (DQN is kind of old, want to try policy gradients)
- vision transformer (ViT) from scratch
- some RLHF experiments maybe

actively updated whenever I'm working through something new.
