"""DAgger warm-start (with Critic warmup) for camera-only JetBot Sumo policies.

Trains the exact SB3 ``CnnLstmPolicy`` (or ``CnnPolicy``) on ``84x84`` RGB sequences using
``JetBotSumoEnv.expert_action()`` (``VisionSumoTeacher``). Because the teacher is vision-consistent
(deterministic search pivot while the opponent is outside the camera FOV, tight proportional aim
once seen), imitation learning does not average opposing hidden-state turns to zero.

After the actor iterations, the critic is warmed up on discounted minimalist returns from the
collected student rollouts with the shared CNN frozen, so the first PPO iterations do not corrupt
the pretrained vision backbone with random critic gradients.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch as th
import torch.nn.functional as F
from stable_baselines3.common.vec_env import VecEnv, VecNormalize


@dataclass
class _Episode:
    obs: np.ndarray        # (L, C, H, W) uint8
    actions: np.ndarray    # (L, 2) float32 teacher actions
    rewards: np.ndarray    # (L,) float32 raw rewards
    completed: bool
    from_student: bool
    outcome: str


def _unique_params(*modules: th.nn.Module | None) -> list[th.nn.Parameter]:
    seen: set[int] = set()
    out: list[th.nn.Parameter] = []
    for mod in modules:
        if mod is None:
            continue
        for p in mod.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                out.append(p)
    return out


def _discounted_returns(rewards: np.ndarray, gamma: float) -> np.ndarray:
    ret = np.empty_like(rewards, dtype=np.float32)
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        running = float(rewards[t]) + gamma * running
        ret[t] = running
    return ret


def _collect_dagger_iteration(
    model: Any,
    vec_env: VecEnv,
    n_steps: int,
    beta: float,
    rng: np.random.Generator,
) -> tuple[list[_Episode], dict[str, float]]:
    """Collect ``n_steps`` transitions using a per-episode teacher/student mixture."""
    n_envs = vec_env.num_envs
    recurrent = hasattr(model.policy, "lstm_actor")
    is_vec_norm = isinstance(vec_env, VecNormalize)

    obs = vec_env.reset()
    use_teacher = rng.random(n_envs) < beta
    ep_starts = np.ones((n_envs,), dtype=bool)
    lstm_state: Any = None

    buf_obs: list[list[np.ndarray]] = [[] for _ in range(n_envs)]
    buf_act: list[list[np.ndarray]] = [[] for _ in range(n_envs)]
    buf_rew: list[list[float]] = [[] for _ in range(n_envs)]
    episodes: list[_Episode] = []

    teacher_outs: list[str] = []
    student_outs: list[str] = []

    model.policy.set_training_mode(False)
    steps_collected = 0
    while steps_collected < n_steps:
        teacher_acts = np.asarray(vec_env.env_method("expert_action"), dtype=np.float32)
        if teacher_acts.ndim == 1:
            teacher_acts = teacher_acts.reshape(n_envs, -1)

        if beta < 1.0:
            if recurrent:
                student_acts, lstm_state = model.predict(
                    obs, state=lstm_state, episode_start=ep_starts, deterministic=True
                )
            else:
                student_acts, _ = model.predict(obs, deterministic=True)
            student_acts = np.clip(np.asarray(student_acts, dtype=np.float32).reshape(n_envs, -1), -1.0, 1.0)
            exec_acts = np.where(use_teacher[:, None], teacher_acts, student_acts)
        else:
            exec_acts = teacher_acts

        for i in range(n_envs):
            buf_obs[i].append(obs[i].copy())
            buf_act[i].append(teacher_acts[i].copy())

        next_obs, norm_rews, dones, infos = vec_env.step(exec_acts)
        raw_rews = vec_env.get_original_reward() if is_vec_norm else norm_rews

        for i in range(n_envs):
            buf_rew[i].append(float(raw_rews[i]))
            if dones[i]:
                outcome = str(infos[i].get("outcome", "unknown"))
                from_student = not bool(use_teacher[i])
                episodes.append(
                    _Episode(
                        obs=np.stack(buf_obs[i], axis=0),
                        actions=np.stack(buf_act[i], axis=0),
                        rewards=np.asarray(buf_rew[i], dtype=np.float32),
                        completed=True,
                        from_student=from_student,
                        outcome=outcome,
                    )
                )
                (student_outs if from_student else teacher_outs).append(outcome)
                buf_obs[i].clear()
                buf_act[i].clear()
                buf_rew[i].clear()
                use_teacher[i] = bool(rng.random() < beta)
                ep_starts[i] = True
            else:
                ep_starts[i] = False

        obs = next_obs
        steps_collected += n_envs

    # Keep long partial rollouts for actor BC (marked completed=False so critic ignores them)
    for i in range(n_envs):
        if len(buf_obs[i]) >= 16:
            episodes.append(
                _Episode(
                    obs=np.stack(buf_obs[i], axis=0),
                    actions=np.stack(buf_act[i], axis=0),
                    rewards=np.asarray(buf_rew[i], dtype=np.float32),
                    completed=False,
                    from_student=not bool(use_teacher[i]),
                    outcome="ongoing",
                )
            )

    def _rate(outs: list[str], target: str) -> float:
        return sum(1 for o in outs if o == target) / len(outs) if outs else float("nan")

    stats = {
        "n_episodes": float(len(teacher_outs) + len(student_outs)),
        "teacher_eps": float(len(teacher_outs)),
        "student_eps": float(len(student_outs)),
        "teacher_win": _rate(teacher_outs, "win"),
        "teacher_loss": _rate(teacher_outs, "loss"),
        "student_win": _rate(student_outs, "win"),
        "student_loss": _rate(student_outs, "loss"),
    }
    return episodes, stats


def _train_actor_bc(
    model: Any,
    episodes: list[_Episode],
    epochs: int,
    batch_seqs: int,
    seq_len: int,
    lr: float,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Supervised sequence training of the CNN + actor LSTM + action head."""
    policy = model.policy
    device = model.device
    recurrent = hasattr(policy, "lstm_actor")

    actor_params = _unique_params(
        policy.features_extractor,
        getattr(policy, "pi_features_extractor", None),
        getattr(policy, "lstm_actor", None),
        policy.mlp_extractor.policy_net,
        policy.action_net,
    )
    optimizer = th.optim.Adam(actor_params, lr=lr)
    scheduler = th.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.1)
    policy.set_training_mode(True)

    last_mse = 0.0
    last_mae = 0.0
    for _ in range(epochs):
        order = rng.permutation(len(episodes))
        tot_sq = 0.0
        tot_abs = 0.0
        tot_n = 0.0

        for start in range(0, len(order), batch_seqs):
            batch = [episodes[int(idx)] for idx in order[start : start + batch_seqs]]
            bsz = len(batch)
            max_len = max(len(ep.obs) for ep in batch)
            c, h, w = batch[0].obs.shape[1:]

            obs_pad = np.zeros((bsz, max_len, c, h, w), dtype=np.uint8)
            act_pad = np.zeros((bsz, max_len, 2), dtype=np.float32)
            mask_pad = np.zeros((bsz, max_len), dtype=np.float32)
            for b, ep in enumerate(batch):
                L = len(ep.obs)
                obs_pad[b, :L] = ep.obs
                act_pad[b, :L] = ep.actions
                mask_pad[b, :L] = 1.0

            if recurrent:
                lstm = policy.lstm_actor
                h_state = th.zeros((lstm.num_layers, bsz, lstm.hidden_size), device=device)
                c_state = th.zeros((lstm.num_layers, bsz, lstm.hidden_size), device=device)

            for t0 in range(0, max_len, seq_len):
                t1 = min(max_len, t0 + seq_len)
                T = t1 - t0
                obs_t = th.as_tensor(obs_pad[:, t0:t1].reshape(bsz * T, c, h, w), device=device)
                act_t = th.as_tensor(act_pad[:, t0:t1].reshape(bsz * T, 2), device=device)
                mask_t = th.as_tensor(mask_pad[:, t0:t1].reshape(bsz * T), device=device)
                denom = mask_t.sum().clamp_min(1.0)

                feats = policy.extract_features(obs_t, policy.pi_features_extractor) if hasattr(policy, "pi_features_extractor") else policy.extract_features(obs_t)
                if isinstance(feats, tuple):
                    feats = feats[0]

                if recurrent:
                    seq_feats = feats.reshape(bsz, T, -1).transpose(0, 1)
                    lstm_out, (h_next, c_next) = policy.lstm_actor(seq_feats, (h_state, c_state))
                    h_state, c_state = h_next.detach(), c_next.detach()
                    latent = policy.mlp_extractor.forward_actor(lstm_out.transpose(0, 1).reshape(bsz * T, -1))
                else:
                    latent = policy.mlp_extractor.forward_actor(feats)

                pred = policy.action_net(latent)
                sq_err = ((pred - act_t) ** 2).mean(dim=-1)
                loss = (sq_err * mask_t).sum() / denom

                optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(actor_params, 1.0)
                optimizer.step()

                with th.no_grad():
                    abs_err = (pred - act_t).abs().mean(dim=-1)
                    tot_sq += float((sq_err * mask_t).sum().item())
                    tot_abs += float((abs_err * mask_t).sum().item())
                    tot_n += float(denom.item())

        last_mse = tot_sq / max(tot_n, 1.0)
        last_mae = tot_abs / max(tot_n, 1.0)
        scheduler.step()

    policy.set_training_mode(False)
    return last_mse, last_mae


def _warmup_critic(
    model: Any,
    episodes: list[_Episode],
    ret_scale: float,
    epochs: int,
    batch_seqs: int,
    seq_len: int,
    lr: float,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Fit critic LSTM + value head to discounted returns with the shared CNN frozen."""
    completed = [ep for ep in episodes if ep.completed and len(ep.obs) > 0]
    if not completed or epochs <= 0:
        return float("nan"), float("nan")

    policy = model.policy
    device = model.device
    recurrent = hasattr(policy, "lstm_actor")
    gamma = float(model.gamma)

    returns_list = [_discounted_returns(ep.rewards, gamma) / max(ret_scale, 1e-6) for ep in completed]
    critic_lstm = getattr(policy, "lstm_critic", None)
    critic_params = _unique_params(critic_lstm, policy.mlp_extractor.value_net, policy.value_net)
    if not critic_params:
        return float("nan"), float("nan")

    optimizer = th.optim.Adam(critic_params, lr=lr)
    policy.set_training_mode(True)

    last_mse = float("nan")
    last_ev = float("nan")
    for _ in range(epochs):
        order = rng.permutation(len(completed))
        preds_all: list[np.ndarray] = []
        tgts_all: list[np.ndarray] = []

        for start in range(0, len(order), batch_seqs):
            idxs = order[start : start + batch_seqs]
            batch = [completed[int(idx)] for idx in idxs]
            rets = [returns_list[int(idx)] for idx in idxs]
            bsz = len(batch)
            max_len = max(len(ep.obs) for ep in batch)
            c, h, w = batch[0].obs.shape[1:]

            obs_pad = np.zeros((bsz, max_len, c, h, w), dtype=np.uint8)
            ret_pad = np.zeros((bsz, max_len), dtype=np.float32)
            mask_pad = np.zeros((bsz, max_len), dtype=np.float32)
            for b, (ep, ret) in enumerate(zip(batch, rets, strict=True)):
                L = len(ep.obs)
                obs_pad[b, :L] = ep.obs
                ret_pad[b, :L] = ret
                mask_pad[b, :L] = 1.0

            if recurrent and critic_lstm is not None:
                h_state = th.zeros((critic_lstm.num_layers, bsz, critic_lstm.hidden_size), device=device)
                c_state = th.zeros((critic_lstm.num_layers, bsz, critic_lstm.hidden_size), device=device)
            elif recurrent and getattr(policy, "shared_lstm", False):
                lstm = policy.lstm_actor
                h_state = th.zeros((lstm.num_layers, bsz, lstm.hidden_size), device=device)
                c_state = th.zeros((lstm.num_layers, bsz, lstm.hidden_size), device=device)

            for t0 in range(0, max_len, seq_len):
                t1 = min(max_len, t0 + seq_len)
                T = t1 - t0
                obs_t = th.as_tensor(obs_pad[:, t0:t1].reshape(bsz * T, c, h, w), device=device)
                ret_t = th.as_tensor(ret_pad[:, t0:t1].reshape(bsz * T), device=device)
                mask_t = th.as_tensor(mask_pad[:, t0:t1].reshape(bsz * T), device=device)
                denom = mask_t.sum().clamp_min(1.0)

                with th.no_grad():
                    feats = policy.extract_features(obs_t, policy.vf_features_extractor) if hasattr(policy, "vf_features_extractor") else policy.extract_features(obs_t)
                    if isinstance(feats, tuple):
                        feats = feats[1]

                if recurrent and critic_lstm is not None:
                    seq_feats = feats.reshape(bsz, T, -1).transpose(0, 1)
                    lstm_out, (h_next, c_next) = critic_lstm(seq_feats, (h_state, c_state))
                    h_state, c_state = h_next.detach(), c_next.detach()
                    latent = policy.mlp_extractor.forward_critic(lstm_out.transpose(0, 1).reshape(bsz * T, -1))
                elif recurrent and getattr(policy, "shared_lstm", False):
                    with th.no_grad():
                        seq_feats = feats.reshape(bsz, T, -1).transpose(0, 1)
                        lstm_out, (h_next, c_next) = policy.lstm_actor(seq_feats, (h_state, c_state))
                        h_state, c_state = h_next.detach(), c_next.detach()
                    latent = policy.mlp_extractor.forward_critic(lstm_out.transpose(0, 1).reshape(bsz * T, -1))
                else:
                    latent = policy.mlp_extractor.forward_critic(feats)

                pred_v = policy.value_net(latent).reshape(-1)
                loss = (((pred_v - ret_t) ** 2) * mask_t).sum() / denom

                optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(critic_params, 1.0)
                optimizer.step()

                valid = mask_t > 0.5
                preds_all.append(pred_v[valid].detach().cpu().numpy())
                tgts_all.append(ret_t[valid].detach().cpu().numpy())

        y_pred = np.concatenate(preds_all)
        y_true = np.concatenate(tgts_all)
        var_y = float(np.var(y_true))
        last_mse = float(np.mean((y_pred - y_true) ** 2))
        last_ev = 1.0 - float(np.var(y_true - y_pred)) / var_y if var_y > 1e-8 else 0.0

    policy.set_training_mode(False)
    return last_mse, last_ev


def dagger_warmstart(
    model: Any,
    vec_env: VecEnv,
    total_steps: int,
    n_iters: int = 4,
    epochs_per_iter: int = 6,
    critic_epochs: int = 6,
    batch_seqs: int = 16,
    seq_len: int = 64,
    lr: float = 3e-4,
    stationary_prob: float = 0.50,
    mixed_strength: float = 0.60,
    seed: int = 42,
    save_path: str | Path | None = None,
    verbose: int = 1,
) -> dict[str, float]:
    """Run DAgger imitation learning + critic warmup directly on an SB3 PPO/RecurrentPPO model."""
    n_iters = max(1, int(n_iters))
    steps_per_iter = max(vec_env.num_envs, int(total_steps) // n_iters)
    betas = [1.0] if n_iters == 1 else [float(b) for b in np.linspace(1.0, 0.0, n_iters)]
    rng = np.random.default_rng(seed)

    # Mix stationary + active opponents during DAgger so the student learns to track both
    vec_env.env_method("set_stationary_prob", float(stationary_prob))
    vec_env.env_method("set_opponent_mode", "mixed", float(mixed_strength))

    dataset: list[_Episode] = []
    max_transitions = max(200_000, total_steps)
    summary: dict[str, float] = {}

    if verbose:
        print(
            f"[DAgger] Starting {n_iters} iter(s) x {steps_per_iter:,} steps "
            f"(betas={[round(b, 2) for b in betas]}, mix={stationary_prob:.0%} stationary + mixed {mixed_strength:.2f})"
        )

    for it, beta in enumerate(betas):
        new_eps, stats = _collect_dagger_iteration(model, vec_env, steps_per_iter, beta, rng)
        dataset.extend(new_eps)
        # Keep memory bounded
        while sum(len(ep.obs) for ep in dataset) > max_transitions and len(dataset) > 1:
            dataset.pop(0)

        mse, mae = _train_actor_bc(
            model=model,
            episodes=dataset,
            epochs=epochs_per_iter,
            batch_seqs=batch_seqs,
            seq_len=seq_len,
            lr=lr,
            rng=rng,
        )
        summary = dict(stats, bc_mse=mse, bc_mae=mae)
        if verbose:
            t_str = f"teacher W={stats['teacher_win']:.0%}/L={stats['teacher_loss']:.0%} ({int(stats['teacher_eps'])})" if stats["teacher_eps"] else ""
            s_str = f"student W={stats['student_win']:.0%}/L={stats['student_loss']:.0%} ({int(stats['student_eps'])})" if stats["student_eps"] else ""
            sep = ", " if (t_str and s_str) else ""
            print(
                f"[DAgger] Iter {it + 1}/{n_iters} (beta={beta:.2f}, total_eps={len(dataset)}): "
                f"{t_str}{sep}{s_str} | bc_mse={mse:.4f}, bc_mae={mae:.4f}"
            )

    # Warm up the critic on student-heavy rollouts (fall back to full dataset if n_iters == 1)
    student_eps = [ep for ep in dataset if ep.from_student and ep.completed]
    critic_eps = student_eps if len(student_eps) >= 20 else dataset
    ret_scale = max(
        float(np.sqrt(vec_env.ret_rms.var + vec_env.epsilon)) if isinstance(vec_env, VecNormalize) else 1.0,
        0.1,
    )
    c_mse, c_ev = _warmup_critic(
        model=model,
        episodes=critic_eps,
        ret_scale=ret_scale,
        epochs=critic_epochs,
        batch_seqs=batch_seqs,
        seq_len=seq_len,
        lr=5e-4,
        rng=rng,
    )
    summary["critic_mse"] = c_mse
    summary["critic_ev"] = c_ev
    if verbose:
        print(f"[DAgger] Critic warmup ({len(critic_eps)} eps, ret_scale={ret_scale:.3f}): mse={c_mse:.4f}, ev={c_ev:.3f}")

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(save_path))
        if verbose:
            print(f"[DAgger] Saved pretrained model to: {save_path}")

    return summary
