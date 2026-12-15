import argparse
import time
from pathlib import Path, WindowsPath

import numpy as np
import torch

from Agent import TrackmaniaAgent
from Env import make_env
from RolloutWorker import RolloutWorker


POLICY_VERSION = 2


def restore_checkpoint(checkpoint, agent, optimizer):
    """Restore compatible weights and optimizer state from a saved PPO checkpoint."""
    saved_state = checkpoint["model_state_dict"]
    current_state = agent.state_dict()
    input_weight_key = "shared.0.weight"
    saved_input_weight = saved_state[input_weight_key]
    current_input_weight = current_state[input_weight_key]
    migrated_observation = saved_input_weight.shape != current_input_weight.shape

    if migrated_observation:
        if (
            saved_input_weight.ndim != 2
            or current_input_weight.ndim != 2
            or saved_input_weight.shape[0] != current_input_weight.shape[0]
            or saved_input_weight.shape[1] > current_input_weight.shape[1]
        ):
            agent.load_state_dict(saved_state)
            return False

        for key, value in saved_state.items():
            if key != input_weight_key and current_state[key].shape != value.shape:
                agent.load_state_dict(saved_state)
                return False

        migrated_weight = torch.zeros_like(current_input_weight)
        migrated_weight[:, : saved_input_weight.shape[1]] = saved_input_weight
        migrated_state = dict(saved_state)
        migrated_state[input_weight_key] = migrated_weight
        agent.load_state_dict(migrated_state)
    else:
        agent.load_state_dict(saved_state)

    optimizer_is_compatible = (
        not migrated_observation
        and checkpoint.get("policy_version") == POLICY_VERSION
    )
    if optimizer_is_compatible:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return optimizer_is_compatible


def compute_gae(rollout, gamma, gae_lambda):
    """Compute GAE advantages and value targets for one collected rollout."""
    rewards = rollout["rewards"]
    values = rollout["values"]
    next_values = rollout["next_values"]
    terminated = rollout["terminated"]
    dones = rollout["dones"]

    advantages = torch.zeros_like(rewards)
    last_advantage = 0.0
    for step in reversed(range(len(rewards))):
        bootstrap_mask = 1.0 - terminated[step]
        continuation_mask = 1.0 - dones[step]
        delta = (
            rewards[step]
            + gamma * next_values[step] * bootstrap_mask
            - values[step]
        )
        last_advantage = (
            delta + gamma * gae_lambda * continuation_mask * last_advantage
        )
        advantages[step] = last_advantage

    return advantages, advantages + values


def train_update(
    agent,
    optimizer,
    rollout,
    *,
    gamma,
    gae_lambda,
    clip_coefficient,
    value_coefficient,
    entropy_coefficient,
    max_gradient_norm,
    epochs,
    minibatch_size,
    device,
):
    advantages, returns = compute_gae(rollout, gamma, gae_lambda)
    observations = rollout["observations"].to(device=device, dtype=torch.float32)
    actions = rollout["actions"].to(device=device, dtype=torch.float32)
    old_log_probabilities = rollout["log_probabilities"].to(device)
    advantages = advantages.to(device)
    returns = returns.to(device)
    advantages = (advantages - advantages.mean()) / (
        advantages.std(unbiased=False) + 1e-8
    )

    sample_count = observations.shape[0]
    batch_size = min(minibatch_size, sample_count)
    losses = []
    agent.train()

    for _ in range(epochs):
        indices = torch.randperm(sample_count, device=device)
        for start in range(0, sample_count, batch_size):
            batch_indices = indices[start : start + batch_size]
            new_log_probabilities, entropy, predicted_values = agent.evaluate_actions(
                observations[batch_indices], actions[batch_indices]
            )

            log_ratio = new_log_probabilities - old_log_probabilities[batch_indices]
            ratio = log_ratio.exp()
            batch_advantages = advantages[batch_indices]
            unclipped_objective = ratio * batch_advantages
            clipped_objective = torch.clamp(
                ratio,
                1.0 - clip_coefficient,
                1.0 + clip_coefficient,
            ) * batch_advantages
            policy_loss = -torch.minimum(
                unclipped_objective, clipped_objective
            ).mean()
            value_loss = 0.5 * (
                returns[batch_indices] - predicted_values
            ).square().mean()
            entropy_bonus = entropy.mean()
            loss = (
                policy_loss
                + value_coefficient * value_loss
                - entropy_coefficient * entropy_bonus
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), max_gradient_norm)
            optimizer.step()

            losses.append(
                (
                    float(policy_loss.detach().item()),
                    float(value_loss.detach().item()),
                    float(entropy_bonus.detach().item()),
                )
            )

    mean_losses = np.asarray(losses, dtype=np.float64).mean(axis=0)
    return {
        "policy_loss": float(mean_losses[0]),
        "value_loss": float(mean_losses[1]),
        "entropy": float(mean_losses[2]),
    }


def load_demonstration(path, observation_size, action_size):
    """Load and validate recorded observation/action pairs."""
    with np.load(path, allow_pickle=False) as data:
        observations = np.asarray(data["observations"], dtype=np.float32)
        actions = np.asarray(data["actions"], dtype=np.float32)

    if observations.ndim != 2 or observations.shape[1] != observation_size:
        raise ValueError(
            f"Demonstration observations must have shape (N, {observation_size}); "
            f"got {observations.shape}"
        )
    if actions.ndim != 2 or actions.shape[1] != action_size:
        raise ValueError(
            f"Demonstration actions must have shape (N, {action_size}); "
            f"got {actions.shape}"
        )
    if observations.shape[0] == 0 or observations.shape[0] != actions.shape[0]:
        raise ValueError("Demonstration must contain matching, non-empty arrays.")
    if not np.isfinite(observations).all() or not np.isfinite(actions).all():
        raise ValueError("Demonstration contains non-finite values.")
    if np.any(actions[:, 0] < -1.0) or np.any(actions[:, 0] > 1.0):
        raise ValueError("Demonstration steering values must be in [-1, 1].")
    if np.any(actions[:, 1] < 0.0) or np.any(actions[:, 1] > 1.0):
        raise ValueError("Demonstration throttle values must be in [0, 1].")
    return observations, actions


def pretrain_from_demonstration(
    agent,
    optimizer,
    observations,
    actions,
    *,
    epochs,
    minibatch_size,
    device,
):
    """Warm-start the policy by matching its actions to recorded controls."""
    if epochs <= 0 or minibatch_size <= 0:
        raise ValueError("epochs and minibatch_size must be positive")

    observations = torch.as_tensor(
        observations, dtype=torch.float32, device=device
    )
    actions = torch.as_tensor(actions, dtype=torch.float32, device=device)
    sample_count = observations.shape[0]
    batch_size = min(minibatch_size, sample_count)
    losses = []
    agent.train()

    for _ in range(epochs):
        indices = torch.randperm(sample_count, device=device)
        for start in range(0, sample_count, batch_size):
            batch_indices = indices[start : start + batch_size]
            distribution, _ = agent(observations[batch_indices])
            predicted_actions = torch.stack(
                (
                    torch.tanh(distribution.loc[..., 0]),
                    torch.sigmoid(distribution.loc[..., 1]),
                ),
                dim=-1,
            )
            loss = (predicted_actions - actions[batch_indices]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().item()))

    return float(np.mean(losses))


def parse_args():
    parser = argparse.ArgumentParser(description="Train Trackmania with PPO.")
    parser.add_argument("--updates", type=int, default=2000)
    parser.add_argument("--rollout-steps", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--minibatch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-coefficient", type=float, default=0.2)
    parser.add_argument("--value-coefficient", type=float, default=0.5)
    parser.add_argument("--entropy-coefficient", type=float, default=0.01)
    parser.add_argument("--max-gradient-norm", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Start fresh instead of resuming an existing checkpoint.",
    )
    parser.add_argument(
        "--demonstration",
        type=Path,
        help="recorded .npz demonstration used to warm-start PPO",
    )
    parser.add_argument(
        "--pretrain-epochs",
        type=int,
        default=10,
        help="behavior-cloning epochs when --demonstration is supplied",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(__file__).resolve().parent
        / "checkpoints"
        / "trackmania_ppo.pt",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if (
        args.updates <= 0
        or args.rollout_steps <= 0
        or args.epochs <= 0
        or args.pretrain_epochs <= 0
    ):
        raise ValueError(
            "updates, rollout-steps, epochs, and pretrain-epochs must be positive"
        )
    if args.minibatch_size <= 0:
        raise ValueError("minibatch-size must be positive")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = make_env(forward_speed_reward_per_second=0.15)
    try:
        agent = TrackmaniaAgent(
            observation_size=env.observation_space.shape[0],
            action_size=env.action_space.shape[0],
        ).to(device)
        optimizer = torch.optim.Adam(agent.parameters(), lr=args.learning_rate)
        worker = RolloutWorker(env, agent, device, seed=args.seed)
        total_steps = 0
        start_update = 1
        args.checkpoint.parent.mkdir(parents=True, exist_ok=True)

        if (
            args.demonstration is not None
            and args.checkpoint.exists()
            and not args.no_resume
        ):
            raise ValueError(
                "A demonstration warm-start cannot be combined with automatic "
                "checkpoint resume; pass --no-resume or choose a new --checkpoint."
            )

        if args.demonstration is not None:
            demo_observations, demo_actions = load_demonstration(
                args.demonstration,
                env.observation_space.shape[0],
                env.action_space.shape[0],
            )
            demo_loss = pretrain_from_demonstration(
                agent,
                optimizer,
                demo_observations,
                demo_actions,
                epochs=args.pretrain_epochs,
                minibatch_size=args.minibatch_size,
                device=device,
            )
            print(
                f"Behavior-cloned from {len(demo_observations)} samples "
                f"for {args.pretrain_epochs} epochs "
                f"(action_loss={demo_loss:.4f})"
            )

        if args.checkpoint.exists() and not args.no_resume:
            with torch.serialization.safe_globals([WindowsPath]):
                checkpoint = torch.load(
                    args.checkpoint,
                    map_location=device,
                    weights_only=True,
                )
            optimizer_restored = restore_checkpoint(checkpoint, agent, optimizer)
            start_update = int(checkpoint["updates"]) + 1
            total_steps = int(checkpoint["total_steps"])
            if not optimizer_restored:
                print(
                    "Checkpoint weights restored; optimizer state reset because "
                    "the policy or observation format changed."
                )
            print(
                f"Resuming from update {start_update - 1} "
                f"({total_steps} steps)"
            )

        for update in range(start_update, args.updates + 1):
            start_time = time.monotonic()
            rollout = worker.collect(args.rollout_steps)
            losses = train_update(
                agent,
                optimizer,
                rollout,
                gamma=args.gamma,
                gae_lambda=args.gae_lambda,
                clip_coefficient=args.clip_coefficient,
                value_coefficient=args.value_coefficient,
                entropy_coefficient=args.entropy_coefficient,
                max_gradient_norm=args.max_gradient_norm,
                epochs=args.epochs,
                minibatch_size=args.minibatch_size,
                device=device,
            )
            total_steps += args.rollout_steps

            interrupted_episode_return = (
                worker.respawn_at_checkpoint_for_update()
            )
            if interrupted_episode_return is not None:
                rollout["episode_returns"].append(interrupted_episode_return)

            completed_returns = rollout["episode_returns"]
            mean_episode_return = (
                float(np.mean(completed_returns))
                if completed_returns
                else float("nan")
            )
            elapsed = time.monotonic() - start_time
            print(
                f"update={update} steps={total_steps} "
                f"reward={rollout['rewards'].mean().item():.3f} "
                f"episode_return={mean_episode_return:.3f} "
                f"policy_loss={losses['policy_loss']:.4f} "
                f"value_loss={losses['value_loss']:.4f} "
                f"entropy={losses['entropy']:.4f} "
                f"steps_per_second={args.rollout_steps / elapsed:.1f}"
            )

            torch.save(
                {
                    "model_state_dict": agent.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "updates": update,
                    "total_steps": total_steps,
                    "policy_version": POLICY_VERSION,
                    "args": {
                        **vars(args),
                        "checkpoint": str(args.checkpoint),
                    },
                },
                args.checkpoint,
            )

        print(f"Saved checkpoint to {args.checkpoint}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
