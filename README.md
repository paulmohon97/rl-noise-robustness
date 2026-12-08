# RL Agent Robustness Under Adversarial Perturbations

This project investigates how vulnerable reinforcement learning agents are to changes in their observations and explores whether training against adversarial perturbations can improve their robustness.

I use **CartPole-v1** and Proximal Policy Optimization (PPO) to study the behavior of an agent under Gaussian noise and gradient-based adversarial attacks. I also explore a game-theoretic perspective by treating the interaction between an agent and an adversary as a two-player competition.

## Motivation

An RL agent may perform very well under normal conditions but fail when its observations are deliberately manipulated. Random perturbations and targeted adversarial attacks can affect an agent differently, even when their magnitudes are comparable.

This raises two questions:

- How does an agent respond to noisy or adversarially manipulated observations?
- Can training against an adversary help an agent maintain its performance under such conditions?

## Experiments

### 1. Baseline: PPO Under Gaussian Observation Noise

**Notebook:** `rl_noise.ipynb`

I first trained a PPO agent on the standard CartPole-v1 environment and evaluated it under different levels of Gaussian observation noise.

The experiment measures how performance changes as the noise level increases.

### 2. Training With Random Observation Noise

**Notebook:** `rl_noise_comparison.ipynb`

I compared a standard PPO agent with an agent trained using randomly sampled Gaussian observation noise.

The noisy training environment samples different noise levels during training. I evaluated both agents under several fixed noise levels to examine whether exposure to noisy observations improves robustness.

The results suggest that noise training can improve performance under stronger Gaussian noise, although it does not guarantee robustness against targeted adversarial attacks.

### 3. Gradient-Based Adversarial Attacks

**Notebook:** `rl_golpo_v0.ipynb`

This experiment introduces FGSM (Fast Gradient Sign Method) to generate targeted perturbations against the agent's current policy.

The attack uses the gradient of the policy's action loss with respect to the observation to construct perturbations:

\[
x_{\mathrm{adv}} = x + \epsilon \cdot \mathrm{sign}(\nabla_x L)
\]

Here, \(x\) is the original observation and \(\epsilon\) controls the perturbation magnitude.

I evaluated three agents:

- Standard PPO agent
- Gaussian noise-trained PPO agent
- Adversarially trained PPO agent (GOLPO v0)

### 4. Adversarial Training: A Game-Theoretic Perspective

**Notebook:** `rl_golpo_v0.ipynb`

I explored the interaction between an RL agent and an adversary as a two-player game.

The agent aims to maximize its expected reward, while the adversary generates perturbations intended to undermine the agent's current policy. As an initial approximation to this interaction, I used FGSM to generate adversarial observations during training.

The adversarial training setup exposes the agent to attacks with varying perturbation strengths. The adversary is activated with a probability of 0.8 at the beginning of each episode, and the attack magnitude is sampled between 0 and 0.2.

This is a preliminary minimax-inspired adversarial training experiment, not a complete game-theoretic solver. The adversary is gradient-based rather than a separately learned policy, and no Nash equilibrium or formal minimax solution is computed.

**Second run:** `rl_golpo_v0_run2.ipynb`

I repeated the experiment to examine whether the observed behavior was consistent across separate runs.

## Results

The following table shows the results from the first GOLPO v0 run. Values represent average episode rewards under FGSM attacks across three random seeds.

| FGSM perturbation (ε) | Standard PPO | Noise-trained PPO | GOLPO v0 |
|---:|---:|---:|---:|
| 0.00 | 500.0 | 464.4 | 500.0 |
| 0.02 | 500.0 | 471.4 | 500.0 |
| 0.05 | 428.6 | 493.5 | 500.0 |
| 0.10 | 434.1 | 130.7 | 124.5 |
| 0.20 | 15.6 | 32.9 | 27.3 |
| 0.30 | 10.7 | 17.8 | 15.7 |

The results show that:

- The standard agent performs well under small perturbations but becomes highly vulnerable as attack strength increases.
- Training with Gaussian noise does not provide reliable protection against FGSM attacks.
- GOLPO v0 maintains strong performance under small adversarial perturbations.
- However, its performance drops substantially under stronger attacks.

The second run shows a similar pattern. These results suggest that adversarial training in this initial setup is not sufficient to provide robustness against stronger perturbations.

## Limitations

This project is an initial experimental study and has several limitations:

- Experiments are conducted only on CartPole-v1.
- The adversary uses a single-step FGSM attack.
- The adversary is not a separately trained agent.
- The perturbations are not normalized according to the scale of individual observation dimensions.
- The experiments use a limited number of environments, seeds, and training configurations.
- The current implementation does not compute a formal minimax solution, Nash equilibrium, or game-theoretic optimal strategy.

## Future Work

Some directions I would like to explore further include:

- Training against stronger iterative attacks, such as Projected Gradient Descent (PGD).
- Developing a separately learned adversary instead of relying only on gradient-based attacks.
- Studying explicit minimax optimization and game-theoretic formulations of agent-adversary interactions.
- Evaluating the approach in more complex reinforcement learning environments.
- Investigating how these ideas extend to the reliability and security of LLM-based agents.

## Repository Structure

```text
rl-noise-robustness/
│
├── README.md
├── rl_noise.ipynb
├── rl_noise_comparison.ipynb
├── rl_adversarial_experiment.ipynb
├── rl_golpo_v0.ipynb
├── rl_golpo_v0_run2.ipynb
├── golpo_v0.png
└── golpo_v0_run2.png
```

## Tools and Libraries

- Python
- Gymnasium
- Stable-Baselines3
- PyTorch
- NumPy
- Matplotlib
- Jupyter Notebook

## Reproducibility

The experiments are implemented in Jupyter notebooks. Open the relevant notebook in Jupyter Notebook or Google Colab and run the cells in sequence.

The reported results are from the saved experimental runs and may vary with random seeds, training conditions, and execution environments.
