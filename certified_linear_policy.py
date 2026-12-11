# Experiment 6 (mathematical): provable robustness margins for a linear controller on CartPole
#
# WHY: In Experiments 1-4 the robustness numbers were measured, never proved. Here we pick a controller
# simple enough that the worst-case attack and a certificate can be written in closed form.
#
# Controller: push right if w . s > 0, otherwise push left, where s = (cart position, cart velocity,
# pole angle, pole angular velocity). w is found by random search (no neural network, no RL library).
#
# MATH (one line each):
#   * For any perturbation d with ||d||_inf <= eps:  |w . d| <= eps * ||w||_1        (Holder's inequality).
#   * So if |w . s| > eps * ||w||_1, NO attack of size eps can flip the action at state s.
#     We call r(s) = |w . s| / ||w||_1 the CERTIFIED RADIUS of the decision at s.
#   * The best single-step attack is also closed-form:  s' = s - eps * sign(w . s) * sign(w)
#     (this is exactly FGSM for a linear policy, so FGSM is optimal here).
#   * CartPole is deterministic given its initial state. So if every step of the clean episode has
#     r(s) > eps, no attack of size eps can change any action, and the attacked reward EQUALS the clean reward.
#
# WHAT THE SCRIPT DOES:
#   1. Finds a linear controller that balances the pole.
#   2. For many initial states, records the certified radius at every step of the clean episode.
#   3. For each eps, reports: fraction of steps that are certified, fraction of episodes that are certified,
#      and the measured reward under the optimal attack and under random +/- eps noise.
#   4. Checks the theorem empirically: every certified episode must keep exactly its clean reward.
#
# HOW TO RUN (Google Colab):
#   1. First cell:   !pip install gymnasium matplotlib
#   2. Second cell:  paste this whole file and run it (about 2-4 minutes, no GPU needed).

import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt

EPS = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3]
N_EPISODES = 40
rng = np.random.default_rng(0)
env = gym.make("CartPole-v1")


def run(w, seed, eps=0.0, mode="clean"):
    """One episode with the linear policy. Returns (total reward, certified radius at every step)."""
    obs, _ = env.reset(seed=int(seed))
    total, radii, done = 0.0, [], False
    l1 = np.sum(np.abs(w))
    while not done:
        score = float(w @ obs)
        radii.append(abs(score) / l1)                       # certified L-inf radius of this decision
        seen = obs
        if mode == "adv":                                   # optimal single-step attack (closed form)
            seen = obs - eps * np.sign(score) * np.sign(w)
        elif mode == "rand":                                # random +/- eps on every coordinate
            seen = obs + eps * rng.choice([-1.0, 1.0], size=obs.shape)
        action = int(w @ seen > 0)
        obs, r, terminated, truncated, _ = env.step(action)
        total += r
        done = terminated or truncated
    return total, np.array(radii)


# 1) random search for a controller that reaches the maximum reward
best_w, best_score = None, -1
for _ in range(300):
    w = rng.normal(size=4)
    score = np.mean([run(w, 1000 + k)[0] for k in range(5)])
    if score > best_score:
        best_w, best_score = w, score
    if best_score >= 500:
        break
w = best_w / np.sum(np.abs(best_w))                         # scale does not change the policy
print("controller w =", np.round(w, 3), "| clean reward over 5 episodes:", best_score)

# 2) clean episodes: reward and certified radii
seeds = rng.integers(0, 10**6, size=N_EPISODES)
clean = [run(w, s) for s in seeds]
clean_reward = np.array([c[0] for c in clean])
min_radius = np.array([c[1].min() for c in clean])
all_radii = np.concatenate([c[1] for c in clean])

# 3) sweep over attack sizes
rows = []
for eps in EPS:
    adv = np.array([run(w, s, eps, "adv")[0] for s in seeds])
    rnd = np.array([run(w, s, eps, "rand")[0] for s in seeds])
    cert_ep = min_radius > eps                              # episode-level certificate
    violations = int(np.sum(cert_ep & (adv != clean_reward)))   # theorem says this must be 0
    rows.append((eps, np.mean(all_radii > eps), np.mean(cert_ep), adv.mean(), rnd.mean(), violations))
    print(f"eps={eps:<6} steps certified={rows[-1][1]:.2f}  episodes certified={rows[-1][2]:.2f}  "
          f"reward(optimal attack)={adv.mean():6.1f}  reward(random)={rnd.mean():6.1f}  theorem violations={violations}")

# 4) plot
e = [r[0] for r in rows]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(e, [r[1] for r in rows], marker="o", label="decisions certified (fraction of steps)")
ax[0].plot(e, [r[2] for r in rows], marker="o", label="episodes fully certified")
ax[0].set_xlabel("attack size eps"); ax[0].set_ylabel("fraction"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[0].set_title("Provable guarantee (Holder bound)")
ax[1].plot(e, [r[3] for r in rows], marker="o", label="optimal attack")
ax[1].plot(e, [r[4] for r in rows], marker="o", label="random +/- eps noise")
ax[1].set_xlabel("attack size eps"); ax[1].set_ylabel("average reward (max 500)"); ax[1].legend(); ax[1].grid(alpha=.3)
ax[1].set_title("Measured reward")
plt.tight_layout(); plt.savefig("certified_linear_policy.png", dpi=150, bbox_inches="tight"); plt.show()
