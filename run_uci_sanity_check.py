"""
UMF-MR Section VI-C: Reproducible Controlled 8-Turn EMA State-Space Sanity Check
Evaluates Eq. (1) EMA state tracking (alpha=0.35) vs. memoryless sliding-window baseline
on a stratified N=500 subset of UCI Optical Recognition of Handwritten Digits (250 episodes).
"""

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import StratifiedShuffleSplit


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)


def run_uci_experiment(n_samples: int = 500, n_episodes: int = 250, alpha: float = 0.35, seed: int = 42):
    rng = np.random.default_rng(seed)
    digits = load_digits()
    X_all, y_all = digits.data / 16.0, digits.target

    splitter = StratifiedShuffleSplit(n_splits=1, train_size=n_samples, random_state=seed)
    idx, _ = next(splitter.split(X_all, y_all))
    X, y = X_all[idx], y_all[idx]

    # Compute ground-truth class prototypes
    prototypes = {c: X[y == c].mean(axis=0) for c in range(10)}

    win_acc = np.zeros(8)
    ema_acc = np.zeros(8)
    win_pcr = np.zeros(8)
    ema_pcr = np.zeros(8)
    win_ttcs = np.zeros(7)
    ema_ttcs = np.zeros(7)
    win_shi = 0
    ema_shi = 0
    total_post_turns = n_episodes * 7

    for ep in range(n_episodes):
        target_idx = int(rng.integers(0, n_samples))
        target_cls = int(y[target_idx])
        target_vec = X[target_idx]

        # Sample 4 distinct-class distractors from the scene pool
        distractor_classes = [c for c in range(10) if c != target_cls]
        scene_classes = [target_cls] + list(rng.choice(distractor_classes, size=4, replace=False))

        m_state = None
        prev_win_pred = None
        prev_ema_pred = None

        for t in range(8):
            sigma_t = 0.08 + 0.045 * t
            obs_t = np.clip(target_vec + rng.normal(0.0, sigma_t, size=target_vec.shape), 0.0, 1.0)

            # Memoryless sliding-window state
            z_win = obs_t
            # UMF-MR EMA state update (Eq. 1)
            if m_state is None:
                m_state = obs_t.copy()
            else:
                m_state = alpha * obs_t + (1.0 - alpha) * m_state

            win_pred = max(scene_classes, key=lambda c: cosine_sim(z_win, prototypes[c]))
            ema_pred = max(scene_classes, key=lambda c: cosine_sim(m_state, prototypes[c]))

            win_acc[t] += (win_pred == target_cls)
            ema_acc[t] += (ema_pred == target_cls)
            win_pcr[t] += (cosine_sim(z_win, prototypes[target_cls]) >= 0.75)
            ema_pcr[t] += (cosine_sim(m_state, prototypes[target_cls]) >= 0.75)

            if t >= 1:
                win_ttcs[t - 1] += (win_pred == prev_win_pred)
                ema_ttcs[t - 1] += (ema_pred == prev_ema_pred)
                win_shi += (win_pred != target_cls)
                ema_shi += (ema_pred != target_cls)

            prev_win_pred = win_pred
            prev_ema_pred = ema_pred

    win_acc = (win_acc / n_episodes) * 100.0
    ema_acc = (ema_acc / n_episodes) * 100.0
    win_pcr = (win_pcr / n_episodes) * 100.0
    ema_pcr = (ema_pcr / n_episodes) * 100.0
    win_ttcs = (win_ttcs / n_episodes) * 100.0
    ema_ttcs = (ema_ttcs / n_episodes) * 100.0

    print("=== Controlled 8-Turn Entity Tracking Sanity Check (UCI Digits, N=500, 250 Episodes) ===")
    print(f"Sliding-Window Acc : T1={win_acc[0]:.1f}% | T8={win_acc[7]:.1f}% | Mean={win_acc.mean():.1f}%")
    print(f"UMF-MR EMA Acc     : T1={ema_acc[0]:.1f}% | T8={ema_acc[7]:.1f}% | Mean={ema_acc.mean():.1f}%")
    print(f"Sliding-Window PCR : T1={win_pcr[0]:.1f}% | T8={win_pcr[7]:.1f}% | Mean={win_pcr.mean():.1f}%")
    print(f"UMF-MR EMA PCR     : T1={ema_pcr[0]:.1f}% | T8={ema_pcr[7]:.1f}% | Mean={ema_pcr.mean():.1f}%")
    print(f"TTCS (t>=2) Mean   : Sliding-Window={win_ttcs.mean():.1f}% vs. UMF-MR EMA={ema_ttcs.mean():.1f}%")
    print(f"Post-Turn-1 SHI ↓  : Sliding-Window={(win_shi/total_post_turns)*100:.1f}% vs. "
          f"UMF-MR EMA={(ema_shi/total_post_turns)*100:.1f}%")


if __name__ == "__main__":
    run_uci_experiment()
