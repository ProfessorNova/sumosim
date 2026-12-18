"""Evaluation & video recording script for trained JetBot Sumo models (PPO or RecurrentPPO)."""

from __future__ import annotations

import argparse
import os
from collections import deque
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from sumosim.env import JetBotSumoEnv
from sumosim.opponents import PolicyOpponent, load_policy
from sumosim.scene import DEFAULT_RAMP_STL_PATH, DEFAULT_STL_PATH


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained JetBot Sumo model.")
    parser.add_argument("model_path", type=str, help="Path to a trained PPO or RecurrentPPO .zip model")
    parser.add_argument("--stl-path", type=str, default=str(DEFAULT_STL_PATH), help="Path to JetBot_Nano.stl")
    parser.add_argument("--ramp-stl-path", type=str, default=str(DEFAULT_RAMP_STL_PATH), help="Path to front sumo ramp STL")
    parser.add_argument("--no-ramp", action="store_true", help="Disable the front sumo ramp")
    parser.add_argument("--episodes", type=int, default=10, help="Number of evaluation bouts")
    parser.add_argument(
        "--opponent",
        type=str,
        default="scripted",
        help="Opponent mode ('stationary', 'random', 'scripted', 'mixed', 'self', or path to another model .zip)",
    )
    parser.add_argument("--opponent-strength", type=float, default=0.85, help="Scripted opponent strength")
    parser.add_argument("--img-size", type=int, default=84, help="Camera observation resolution")
    parser.add_argument("--n-stack", type=int, default=None, help="Frame stack count (default: from the model)")
    parser.add_argument("--no-randomize", action="store_true", help="Nominal robot and scene instead of random ones")
    parser.add_argument("--out-rule", choices=["wheel", "center", "full"], default="wheel", help="Ring-out rule")
    parser.add_argument("--deterministic", action="store_true", help="Use deterministic policy actions")
    parser.add_argument("--record-video", type=str, default=None, help="Output MP4 path to record bouts")
    parser.add_argument("--human", action="store_true", help="Open live interactive MuJoCo viewer")
    parser.add_argument("--seed", type=int, default=100, help="Evaluation seed")
    parser.add_argument("--device", type=str, default="auto", help="PyTorch device")
    parser.add_argument("--max-steps", type=int, default=300, help="Control steps per bout (20 per second)")
    parser.add_argument("--label", type=str, default=None, help="Text drawn in the top left corner of the video")
    return parser.parse_args()


def _caption(frame: np.ndarray, text: str) -> np.ndarray:
    im = Image.fromarray(frame)
    draw = ImageDraw.Draw(im)
    w = 8 + 6 * len(text)
    draw.rectangle([4, 4, 4 + w, 22], fill=(0, 0, 0))
    draw.text((8, 8), text, fill=(255, 255, 255))
    return np.asarray(im)


def _prepare_model_obs(frames: deque[np.ndarray], expected_shape: tuple[int, ...]) -> np.ndarray:
    stacked = np.concatenate(list(frames), axis=-1) if len(frames) > 1 else frames[0]
    if len(expected_shape) == 3 and expected_shape[0] == stacked.shape[2] and expected_shape[1] == stacked.shape[0]:
        return np.transpose(stacked, (2, 0, 1))
    return stacked


def main() -> None:
    args = parse_args()
    model = load_policy(args.model_path, device=args.device)
    recurrent = hasattr(model.policy, "lstm_actor")
    expected_shape = tuple(model.observation_space.shape)

    # Infer n_stack from model observation space if possible
    channels = expected_shape[0] if expected_shape[0] < expected_shape[1] else expected_shape[-1]
    inferred_stack = max(1, channels // 3)
    n_stack = args.n_stack or inferred_stack

    render_mode = "human" if args.human else ("rgb_array" if args.record_video else None)

    opp_controller = None
    opp_mode = "scripted"
    if args.opponent == "self":
        opp_controller = PolicyOpponent(model, n_stack=n_stack, deterministic=args.deterministic)
    elif Path(args.opponent).exists():
        opp_model = load_policy(args.opponent, device=args.device)
        opp_controller = PolicyOpponent(opp_model, n_stack=n_stack, deterministic=args.deterministic)
    else:
        opp_mode = args.opponent

    env = JetBotSumoEnv(
        stl_path=args.stl_path,
        ramp_stl_path=None if args.no_ramp else args.ramp_stl_path,
        img_width=args.img_size,
        img_height=args.img_size,
        opponent_mode=opp_mode,
        opponent_strength=args.opponent_strength,
        opponent_controller=opp_controller,
        render_mode=render_mode,
        randomize=not args.no_randomize,
        out_rule=args.out_rule,
        max_steps=args.max_steps,
    )

    wins = losses = draws = timeouts = 0
    rewards: list[float] = []
    lengths: list[int] = []
    frames_out: list[np.ndarray] = []

    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.seed + ep)
        frame_buf: deque[np.ndarray] = deque([obs] * n_stack, maxlen=n_stack)
        lstm_state = None
        episode_start = np.ones((1,), dtype=bool)

        caption = f"{args.label + ' | ' if args.label else ''}episode {ep + 1}/{args.episodes} vs {args.opponent} " \
                  f"({info.get('opponent_type')})"
        if args.record_video:
            frame = env.render()
            if frame is not None:
                frames_out.append(_caption(frame, caption))

        ep_reward = 0.0
        steps = 0
        done = False

        while not done:
            model_obs = _prepare_model_obs(frame_buf, expected_shape)
            if recurrent:
                action, lstm_state = model.predict(model_obs, state=lstm_state, episode_start=episode_start,
                                                   deterministic=args.deterministic)
                episode_start = np.zeros((1,), dtype=bool)
            else:
                action, _ = model.predict(model_obs, deterministic=args.deterministic)
            obs, r, terminated, truncated, info = env.step(action)
            frame_buf.append(obs)
            ep_reward += r
            steps += 1
            done = terminated or truncated

            if args.record_video:
                frame = env.render()
                if frame is not None:
                    frames_out.append(_caption(frame, caption))

        outcome = info.get("outcome", "unknown")
        if args.record_video and frames_out:     # hold the last frame for a second, with the result
            frames_out.extend([_caption(frames_out[-1], f"{caption}: {outcome}")] * 20)
        if outcome == "win":
            wins += 1
        elif outcome == "loss":
            losses += 1
        elif outcome == "draw":
            draws += 1
        else:
            timeouts += 1

        rewards.append(ep_reward)
        lengths.append(steps)
        print(f"Episode {ep + 1:2d}/{args.episodes}: outcome={outcome:7s} steps={steps:3d} reward={ep_reward:+6.2f} "
              f"opponent={info.get('opponent_type')}")

    env.close()

    n = max(1, args.episodes)
    print("\n--- Evaluation Summary ---")
    print(f"Wins:     {wins}/{n} ({100.0 * wins / n:.1f}%)")
    print(f"Losses:   {losses}/{n} ({100.0 * losses / n:.1f}%)")
    print(f"Draws:    {draws}/{n} ({100.0 * draws / n:.1f}%)")
    print(f"Timeouts: {timeouts}/{n} ({100.0 * timeouts / n:.1f}%)")
    print(f"Mean reward: {np.mean(rewards):+.2f} +/- {np.std(rewards):.2f}")
    print(f"Mean length: {np.mean(lengths):.1f} steps")

    if args.record_video and frames_out:
        out_path = Path(args.record_video)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(str(out_path), frames_out, fps=20)
        print(f"Saved evaluation video ({len(frames_out)} frames) to: {out_path}")


if __name__ == "__main__":
    main()
