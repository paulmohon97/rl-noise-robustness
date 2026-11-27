# RL Noise Robustness

A small study of how robust a reinforcement learning agent is to noisy observations, and whether training with noise helps.

Environment: CartPole-v1 (Gymnasium). Algorithm: PPO (Stable-Baselines3).

## Experiments

**1. `rl_noise_experiment.py`: how fragile is a standard agent?**
A PPO agent is trained without noise, then tested with Gaussian noise of increasing standard deviation (0 to 1.0) added to its observations.

![Experiment 1](noise_robustness.png)

The agent reaches the maximum reward of 500 with no noise and stays near-perfect up to a noise level of 0.1. Performance collapses sharply around 0.2, and the agent largely fails at 0.5 and above.

**2. `rl_noise_comparison.py`: does training with noise help?**
A second agent is trained with random noise (level drawn between 0 and 0.3 each episode). Both agents are tested at the same noise levels over 3 seeds, with 20 test episodes per level.

![Experiment 2](noise_robustness_comparison.png)

The noise-trained agent is clearly more robust at moderate noise (roughly 440 vs 230 reward at a noise level of 0.2) at a small cost in clean conditions (roughly 490 vs 500). Both agents fail at a noise level of 1.0.

**3. `rl_adversarial_experiment.py`: random vs adversarial perturbation**
Both agents are tested with random perturbations (plus or minus eps on each observation value) and with an FGSM adversarial attack of the same size.

![Experiment 3](adversarial_robustness.png)

The adversarial attack is far more damaging than random perturbation of the same size. The noise-trained agent holds up against random perturbation but collapses under FGSM from eps = 0.1, so training on random noise gives a false sense of security.

## Limitations

- One small environment, and only a few seeds and test episodes.
- FGSM is a single-step attack. Stronger attacks were not tested.
- Perturbation sizes are not normalized to the scale of each observation dimension.

## Next steps

- Train against adversarial perturbations (a minimax / game-theoretic setup) and re-test.
- Try a more complex environment and more seeds.

## Run it

```
pip install gymnasium stable-baselines3 matplotlib
python rl_noise_experiment.py
python rl_noise_comparison.py
python rl_adversarial_experiment.py
```

Each script saves its plot as a PNG in the working directory.