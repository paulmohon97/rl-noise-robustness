
# GOLPO v0_run2: adversarial training + FGSM and Random attack evaluation
#
# Three PPO agents on CartPole-v1:
#   (A) Standard:       trained on clean observations
#   (B) Noise-trained:  trained with random Gaussian noise
#   (C) Adv-trained:    trained while being attacked by FGSM
#
# Evaluation:
#   1. FGSM attack
#   2. Uniform Random L-infinity attack
#
# IMPORTANT:
# - Original training procedure is preserved.
# - SEEDS remains [0, 1].
# - Random evaluation is test-time only.
# - Random evaluation uses uniform noise, NOT Gaussian noise.

import numpy as np
import torch
import gymnasium as gym
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

SEEDS = [0, 1]
EPS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.3]

TRAIN_STEPS = 150_000
EPISODES = 10
TRAIN_MAX_EPS = 0.1
ATTACK_PROB = 0.8


# --------------------------------------------------
# FGSM ATTACK
# --------------------------------------------------

def fgsm_attack(model, obs, eps):
    """Shift each observation value by +eps or -eps in the
    direction that most reduces the probability of the
    action the agent would normally choose."""

    if eps == 0:
        return obs

    x = torch.as_tensor(
        obs, dtype=torch.float32
    ).unsqueeze(0).to(model.device)

    x.requires_grad_(True)

    dist = model.policy.get_distribution(x).distribution
    best_action = dist.probs.argmax(dim=1).detach()

    loss = -dist.log_prob(best_action).sum()

    model.policy.zero_grad()
    loss.backward()

    adv = x + eps * x.grad.sign()

    return adv.detach().cpu().numpy()[0].astype(np.float32)


# --------------------------------------------------
# RANDOM GAUSSIAN TRAINING NOISE
# --------------------------------------------------

class RandomNoiseObs(gym.ObservationWrapper):
    """Training only: random Gaussian noise,
    with a new noise level each episode."""

    def __init__(self, env, random_max=0.3):
        super().__init__(env)
        self.random_max = random_max
        self.sigma = 0.0

    def reset(self, **kwargs):
        self.sigma = np.random.uniform(0, self.random_max)
        return super().reset(**kwargs)

    def observation(self, obs):
        return (
            obs + np.random.normal(
                0, self.sigma, size=obs.shape
            )
        ).astype(np.float32)


# --------------------------------------------------
# ADVERSARIAL TRAINING
# --------------------------------------------------

class AdversaryObs(gym.ObservationWrapper):
    """Training only: the adversary attacks the agent's
    current policy while it learns."""

    def __init__(
        self,
        env,
        max_eps=TRAIN_MAX_EPS,
        attack_prob=ATTACK_PROB
    ):
        super().__init__(env)

        self.max_eps = max_eps
        self.attack_prob = attack_prob
        self.eps = 0.0
        self.model = None

    def reset(self, **kwargs):
        attacked = np.random.rand() < self.attack_prob

        self.eps = (
            np.random.uniform(0, self.max_eps)
            if attacked else 0.0
        )

        return super().reset(**kwargs)

    def observation(self, obs):
        if self.model is None or self.eps == 0:
            return obs

        return fgsm_attack(self.model, obs, self.eps)


# --------------------------------------------------
# FGSM EVALUATION
# --------------------------------------------------

def evaluate(model, eps):

    env = gym.make("CartPole-v1")
    totals = []

    for _ in range(EPISODES):

        obs, _ = env.reset()
        done, total = False, 0

        while not done:

            seen = fgsm_attack(model, obs, eps)

            action, _ = model.predict(
                seen, deterministic=True
            )

            obs, r, terminated, truncated, _ = env.step(action)

            total += r
            done = terminated or truncated

        totals.append(total)

    env.close()

    return np.mean(totals)


# --------------------------------------------------
# RANDOM L-INFINITY EVALUATION
# --------------------------------------------------

def evaluate_random(model, eps):
    """
    Test-time Uniform Random L-infinity attack.

    Each observation value receives an independent
    perturbation sampled uniformly from [-eps, +eps].

    This is NOT Gaussian noise.
    """

    env = gym.make("CartPole-v1")
    totals = []

    for _ in range(EPISODES):

        obs, _ = env.reset()
        done, total = False, 0

        while not done:

            noise = np.random.uniform(
                -eps, eps, size=obs.shape
            )

            noisy_obs = (
                obs + noise
            ).astype(np.float32)

            action, _ = model.predict(
                noisy_obs, deterministic=True
            )

            obs, r, terminated, truncated, _ = env.step(action)

            total += r
            done = terminated or truncated

        totals.append(total)

    env.close()

    return np.mean(totals)


# --------------------------------------------------
# AGENTS AND RESULTS
# --------------------------------------------------

names = [
    "Standard",
    "Noise-trained",
    "Adv-trained (GOLPO v0)"
]

results = {n: [] for n in names}
random_results = {n: [] for n in names}


# --------------------------------------------------
# TRAINING LOOP
# ORIGINAL TRAINING PROCEDURE PRESERVED
# --------------------------------------------------

for seed in SEEDS:

    print(f"--- seed {seed}: standard ---")

    a = PPO(
        "MlpPolicy",
        gym.make("CartPole-v1"),
        verbose=0,
        seed=seed
    )

    a.learn(total_timesteps=TRAIN_STEPS)


    print(f"--- seed {seed}: noise-trained ---")

    b = PPO(
        "MlpPolicy",
        RandomNoiseObs(gym.make("CartPole-v1")),
        verbose=0,
        seed=seed
    )

    b.learn(total_timesteps=TRAIN_STEPS)


    print(f"--- seed {seed}: adversarially trained ---")

    adv_env = AdversaryObs(gym.make("CartPole-v1"))

    c = PPO(
        "MlpPolicy",
        adv_env,
        verbose=0,
        seed=seed
    )

    adv_env.model = c

    c.learn(total_timesteps=TRAIN_STEPS)


    # Evaluate the SAME trained models under both attacks

    for name, model in zip(names, [a, b, c]):

        print(f"Evaluating {name}, seed {seed}: FGSM")

        results[name].append([
            evaluate(model, e) for e in EPS
        ])

        print(f"Evaluating {name}, seed {seed}: Random")

        random_results[name].append([
            evaluate_random(model, e) for e in EPS
        ])


# --------------------------------------------------
# FGSM RESULTS
# --------------------------------------------------

print("\nAverage reward under FGSM attack:")
print("eps".ljust(26) + "".join(f"{e:>12.2f}" for e in EPS))

for name in names:

    arr = np.array(results[name])

    means = arr.mean(axis=0)
    stds = arr.std(axis=0)

    print("\n" + name)

    print("Mean".ljust(26) + "".join(
        f"{m:>12.1f}" for m in means
    ))

    print("Std".ljust(26) + "".join(
        f"{s:>12.1f}" for s in stds
    ))


# --------------------------------------------------
# RANDOM RESULTS
# --------------------------------------------------

print("\nAverage reward under Uniform Random L-infinity attack:")
print("eps".ljust(26) + "".join(f"{e:>12.2f}" for e in EPS))

for name in names:

    arr = np.array(random_results[name])

    means = arr.mean(axis=0)
    stds = arr.std(axis=0)

    print("\n" + name)

    print("Mean".ljust(26) + "".join(
        f"{m:>12.1f}" for m in means
    ))

    print("Std".ljust(26) + "".join(
        f"{s:>12.1f}" for s in stds
    ))


# --------------------------------------------------
# FGSM PLOT
# --------------------------------------------------

plt.figure(figsize=(8, 5))

for name in names:

    arr = np.array(results[name])

    plt.errorbar(
        EPS,
        arr.mean(axis=0),
        yerr=arr.std(axis=0),
        marker="o",
        capsize=4,
        label=name
    )

plt.xlabel("FGSM attack size (eps)")
plt.ylabel("Average episode reward (max 500)")
plt.title(f"CartPole PPO under FGSM attack ({len(SEEDS)} seeds)")
plt.legend()
plt.grid(alpha=0.3)

plt.savefig("golpo_v0_run2_FGSM.png", dpi=150, bbox_inches="tight")
plt.show()


# --------------------------------------------------
# RANDOM PLOT
# --------------------------------------------------

plt.figure(figsize=(8, 5))

for name in names:

    arr = np.array(random_results[name])

    plt.errorbar(
        EPS,
        arr.mean(axis=0),
        yerr=arr.std(axis=0),
        marker="o",
        capsize=4,
        label=name
    )

plt.xlabel("Uniform Random L-infinity attack size (eps)")
plt.ylabel("Average episode reward (max 500)")
plt.title(
    f"CartPole PPO under Random attack ({len(SEEDS)} seeds)"
)

plt.legend()
plt.grid(alpha=0.3)

plt.savefig("golpo_v0_run2_Random.png", dpi=150, bbox_inches="tight")
plt.show()
