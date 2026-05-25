import os
import json
import time
import random
import numpy as np
import statistics
from typing import Tuple, List, Dict, Any, Optional

import src.utils as utils
from .memory_agent import MemoryAgent
from .our_agent import OurAgent
from .naive_agent import NaiveAgent
from .awm_agent import AWMAgent
from .env import JerichoEnv

class StateNode:
    def __init__(self, state, reward=0.0):
        self.state = state
        self.reward = reward 
        self.response = ""

class GameEvaluator:
    
    def __init__(self, args):
        self.args = args
        self.benchmark = getattr(self.args, "benchmark", "jericho")

        run_name = self.args.game_name if self.benchmark == "jericho" else self.benchmark
        self.base_output_path = os.path.join(self.args.output_path, run_name)
        os.makedirs(self.base_output_path, exist_ok=True)

        if self.args.seed is None:
            self.args.seed = random.randint(0, 100000)

        np.random.seed(self.args.seed)
        random.seed(self.args.seed)

        # ВАЖНО: rom_path нужен только для Jericho.
        # Для ALFWorld путь к ROM не существует, среда поднимается из config.yaml.
        if self.benchmark == "jericho":
            self.args.rom_path = os.path.join(
                self.args.rom_path,
                utils.game_file(self.args.game_name),
            )
        elif self.benchmark == "alfworld":
            if not getattr(self.args, "alfworld_config", None):
                raise ValueError(
                    "For --benchmark alfworld you must provide --alfworld_config "
                    "with path to ALFWorld config.yaml."
                )
        else:
            raise ValueError(f"Unsupported benchmark: {self.benchmark}")

    def _make_env(self, episode_seed: int):
        """
        Create a benchmark-specific environment with a unified interface:

            ob, info = env.reset()
            ob, reward, done, info = env.step(action)

        Required info fields downstream:
            info["score"] : cumulative score / success score
            info["valid"] : list[str] of admissible actions
            info["look"]  : textual state description, can duplicate ob
            info["inv"]   : inventory text or empty string
        """
        if self.benchmark == "jericho":
            return JerichoEnv(
                rom_path=self.args.rom_path,
                seed=episode_seed,
                step_limit=self.args.env_step_limit,
            )

        if self.benchmark == "alfworld":
            # Lazy import: Jericho runs should not require alfworld to be installed.
            from .alfworld_env import ALFWorldEnvWrapper

            return ALFWorldEnvWrapper(
                config_path=self.args.alfworld_config,
                split=self.args.alfworld_split,
                seed=episode_seed,
                step_limit=self.args.env_step_limit,
                task_manifest_path=getattr(self.args, "alfworld_task_manifest", None),
                rebuild_task_manifest=getattr(self.args, "rebuild_alfworld_task_manifest", False),
            )

        raise ValueError(f"Unsupported benchmark: {self.benchmark}")

    def _patch_valid_actions_if_needed(self, ob: str, info: Dict[str, Any]) -> None:
        """
        Benchmark-specific hacks that should not affect ALFWorld.
        The technician action is specific to the original Jericho game setup.
        """
        if self.benchmark != "jericho":
            return

        valid_actions = info.get("valid")
        if not isinstance(valid_actions, list):
            return

        if "technician" in ob.lower() and "copier technician" not in ob.lower():
            if "ask technician about gate" not in valid_actions:
                valid_actions.append("ask technician about gate")

    def _log_invalid_action_if_needed(
        self,
        action: str,
        valid_actions: Optional[list],
        output,
    ) -> None:
        """
        We only log invalid actions, but do not replace them with a fallback action.
        Replacing actions would silently change the evaluated policy.
        """
        if not self.args.use_valid_actions:
            return

        if not valid_actions:
            return

        if action not in valid_actions:
            output.write(
                "[INVALID_ACTION_WARNING] The chosen action is not in the current "
                "valid action list. It will still be sent to the environment as-is.\n"
            )


    def _resolve_eval_runs(self) -> int:
        """
        Resolve how many episodes to run.

        For ALFWorld:
        eval_runs > 0: run exactly that many episodes
        eval_runs <= 0: run the whole selected split
        """
        requested_runs = int(getattr(self.args, "eval_runs", 50))

        if self.benchmark != "alfworld":
            if requested_runs <= 0:
                raise ValueError("--eval_runs must be positive for Jericho.")
            return requested_runs

        if requested_runs > 0:
            return requested_runs

        # For full ALFWorld split, create a temporary env only to read num_games.
        env = self._make_env(episode_seed=self.args.seed or 0)
        try:
            if not hasattr(env, "get_num_games"):
                raise RuntimeError(
                    "ALFWorld environment wrapper does not expose get_num_games()."
                )

            num_games = env.get_num_games()
            if num_games <= 0:
                raise RuntimeError(
                    "Could not determine ALFWorld split size. "
                    "Check alfworld_config, split name and data paths."
                )

            print(
                f"[ALFWorld] --eval_runs <= 0, running full split: "
                f"{num_games} games."
            )
            return num_games
        finally:
            if hasattr(env, "close"):
                env.close()

    def run_evaluation(self) -> Dict[str, Any]:
        num_eval_runs = self._resolve_eval_runs()

        repeat = int(getattr(self.args, "repeat", 5))

        if repeat <= 0:
            raise ValueError("--repeat must be a positive integer.")

        if self.benchmark != "alfworld" and repeat != 1:
            raise ValueError("--repeat is currently supported only for --benchmark alfworld.")

        num_tasks = num_eval_runs
        total_episodes = num_tasks * repeat if self.benchmark == "alfworld" else num_eval_runs

        print(f"\n--- STARTING EVALUATION ---")
        print(f"Game: {self.args.game_name}, Agent LLM Model: {self.args.llm_model}")
        if self.benchmark == "alfworld":
            print(
                f"Agent Type: {self.args.agent_type}, Tasks: {num_tasks}, "
                f"Repeat per task: {repeat}, Total episodes: {total_episodes}"
            )
        else:
            print(f"Agent Type: {self.args.agent_type}, Runs for statistics: {num_eval_runs}")
        print(f"Base Seed for evaluation session: {self.args.seed}")
        
        model_slug = self.args.llm_model.replace('/', '_').replace('\\', '_')
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        self.log_dir = os.path.join(self.base_output_path, self.args.agent_type, model_slug, timestamp)
        os.makedirs(self.log_dir, exist_ok=True)
                
        print(f"Episode logs and summary will be in: {self.log_dir}")
        
        if self.args.agent_type == 'memory':
            agent = MemoryAgent(self.args, guiding_prompt="")
        elif self.args.agent_type == 'our':
            agent = OurAgent(self.args, guiding_prompt="")
        elif self.args.agent_type == 'naive':
            agent = NaiveAgent(self.args, guiding_prompt="")
        elif self.args.agent_type == 'awm':
            agent = AWMAgent(self.args, guiding_prompt="")
        else:
            raise ValueError(f"Unknown agent type: {self.args.agent_type}.")
        scores = []

        if self.benchmark == "alfworld":
            episode_specs = [
                {
                    "episode_num": task_idx * repeat + attempt_idx,
                    "task_idx": task_idx,
                    "attempt_idx": attempt_idx,
                }
                for task_idx in range(num_tasks)
                for attempt_idx in range(repeat)
            ]
        else:
            episode_specs = [
                {
                    "episode_num": i,
                    "task_idx": None,
                    "attempt_idx": None,
                }
                for i in range(num_eval_runs)
            ]

        task_scores: Dict[int, List[float]] = {}

        for run_idx, spec in enumerate(episode_specs):
            episode_num = spec["episode_num"]
            task_idx = spec["task_idx"]
            attempt_idx = spec["attempt_idx"]

            if self.benchmark == "alfworld":
                print(
                    f"\nStarting ALFWorld task {task_idx + 1}/{num_tasks}, "
                    f"attempt {attempt_idx + 1}/{repeat} "
                    f"(episode {run_idx + 1}/{total_episodes})..."
                )
            else:
                print(f"\nStarting game run {run_idx + 1}/{total_episodes}...")

            current_score, _ = self.run_game_episode(
                agent,
                episode_num=episode_num,
                task_index=task_idx,
                attempt_index=attempt_idx,
            )

            scores.append(current_score)

            if self.benchmark == "alfworld":
                task_scores.setdefault(task_idx, []).append(current_score)
                print(
                    f"Task {task_idx + 1}/{num_tasks}, "
                    f"attempt {attempt_idx + 1}/{repeat} finished. "
                    f"Score: {current_score}"
                )
            else:
                print(f"Run {run_idx + 1}/{total_episodes} finished. Score: {current_score}")
            
            average_score = statistics.mean(scores)
            stdev_score = statistics.stdev(scores) if len(scores) > 1 else 0
            
            print(f"\n--- EVALUATION SUMMARY ({self.args.agent_type} method) ---")
            print(f"Agent LLM Model: {self.args.llm_model}")
            print(f"Number of final evaluation runs: {total_episodes}")
            print(f"Individual Scores: {scores}")
            print(f"Average Score: {average_score:.2f}")
            print(f"Standard Deviation: {stdev_score:.2f}")
            
            model_slug = self.args.llm_model.replace('/', '_').replace('\\', '_')
            summary_file_name = f"evaluation_summary_{self.args.agent_type}_{model_slug}_{timestamp}.json"
            summary_path = os.path.join(self.log_dir, summary_file_name)

            if self.benchmark == "alfworld":
                final_scores = [
                    attempts[-1]
                    for _, attempts in sorted(task_scores.items())
                    if attempts
                ]

                average_success_rate = (
                    sum(1.0 if score > 0 else 0.0 for score in scores) / len(scores)
                    if scores else 0.0
                )
                final_success_rate = (
                    sum(1.0 if score > 0 else 0.0 for score in final_scores) / len(final_scores)
                    if final_scores else 0.0
                )
            else:
                final_scores = []
                average_success_rate = None
                final_success_rate = None
            
            summary_data = {
                "individual_scores": scores,
                "average_score": average_score,
                "stdev_score": stdev_score,
                "timestamp_evaluation_session_start": timestamp,
                "timestamp_summary_created": time.strftime("%Y%m%d-%H%M%S"),
                "all_args": vars(self.args),
                "success": True,

                # ALFWorld/WebArena-style fields.
                "num_tasks": num_tasks if self.benchmark == "alfworld" else None,
                "repeat": repeat if self.benchmark == "alfworld" else None,
                "total_episodes": total_episodes,
                "task_scores": task_scores if self.benchmark == "alfworld" else None,
                "final_scores": final_scores if self.benchmark == "alfworld" else None,
                "average_success_rate": average_success_rate,
                "final_success_rate": final_success_rate,
            }
            
            with open(summary_path, 'w') as f:
                json.dump(summary_data, f, indent=4)

            if self.benchmark == "alfworld":
                print(f"Average Success Rate: {average_success_rate:.4f}")
                print(f"Final Success Rate: {final_success_rate:.4f}")

        return summary_data


    def run_game_episode(
        self,
        agent,
        episode_num: int = 0,
        task_index: Optional[int] = None,
        attempt_index: Optional[int] = None,
    ):
        self.args.llm_model_name_for_log = self.args.llm_model.replace("/", "_")

        timestamp = time.strftime("%Y%m%d-%H%M%S")
        log_file_name = f"episode_{episode_num:03d}_{timestamp}.txt"
        log_file_path = os.path.join(self.log_dir, log_file_name)
        os.makedirs(self.log_dir, exist_ok=True)

        if self.benchmark == "alfworld" and task_index is not None:
            # Keep split order stable across repeated attempts.
            episode_seed = self.args.seed if self.args.seed is not None else 0
        else:
            episode_seed = (
                self.args.seed + episode_num
                if self.args.seed is not None
                else random.randint(0, 1000000)
            )

        env = self._make_env(episode_seed=episode_seed)
        done = False
        score = 0.0

        try:
            if self.benchmark == "alfworld" and task_index is not None:
                if not hasattr(env, "reset_to_task_index"):
                    raise RuntimeError(
                        "ALFWorldEnvWrapper must implement reset_to_task_index() "
                        "for WebArena-style repeated evaluation."
                    )
                ob, info = env.reset_to_task_index(task_index)
            else:
                ob, info = env.reset()

            score = info.get("score", 0.0)

            with open(log_file_path, "w", encoding="utf-8") as output:
                output.write(
                    f"Benchmark: {self.benchmark}, "
                    f"Game: {self.args.game_name}, "
                    f"Model: {self.args.llm_model}, "
                    f"Episode: {episode_num}, "
                    f"Task index: {task_index}, "
                    f"Attempt index: {attempt_index}, "
                    f"Seed for episode: {episode_seed}\n"
                )

                if info.get("task_desc"):
                    output.write(f"Task: {info['task_desc']}\n")
                    print(
                        f"[ALFWorld task] task_idx={task_index}, "
                        f"attempt={attempt_index}: {info['task_desc']}"
                    )

                if info.get("game_file"):
                    output.write(f"Game file: {info['game_file']}\n")
                    print(
                        f"[ALFWorld game_file] task_idx={task_index}, "
                        f"attempt={attempt_index}: {info['game_file']}"
                    )

                if self.benchmark == "alfworld":
                    output.write(
                        f"ALFWorld task_index={task_index}, "
                        f"attempt_index={attempt_index}, "
                        f"repeat={getattr(self.args, 'repeat', 1)}\n"
                    )

                agent.start_episode()
                output.write(f"Guiding prompt: {agent.guiding_prompt}\n")

                for step in range(self.args.env_step_limit):
                    state_node = StateNode(state=ob)

                    self._patch_valid_actions_if_needed(ob, info)

                    action, raw_llm_output = agent.generate_action(state_node, info=info)

                    valid_actions = (
                        info.get("valid", [])
                        if self.args.use_valid_actions
                        else None
                    )

                    output.write("==========\n")
                    output.write(f"[STEP] {step}\n")
                    output.write("----------\n")
                    output.write(f"[OBS] {ob}\n")
                    output.write("----------\n")
                    output.write(f"[INV] {info.get('inv', 'N/A')}\n")

                    if valid_actions:
                        output.write(f"[VALID_ACTIONS] {valid_actions}\n")

                    output.write(f"[RAW_LLM_OUTPUT] {raw_llm_output}\n")
                    output.write(f"[CHOSEN_ACTION] {action}\n")

                    self._log_invalid_action_if_needed(
                        action=action,
                        valid_actions=valid_actions,
                        output=output,
                    )

                    output.write("----------\n")

                    prev_ob = ob
                    ob, reward, done, info = env.step(action)

                    # For Jericho this is usually cumulative game score.
                    # For ALFWorld wrapper we will also expose cumulative score/success here.
                    score = info.get("score", score + reward)

                    output.write(f"[REWARD] {reward}\n")
                    output.write(f"[CUM_REWARD] {score}\n")
                    output.write("----------\n")

                    # Feed reward and score back into the agent for cross-episode memory.
                    # Keep this non-fatal because not all agent types need this hook.
                    try:
                        agent.update_game_history_reward(reward, score)
                    except Exception:
                        pass

                    prev_ob_short = prev_ob[:70].replace("\n", " ").ljust(70)
                    action_short = str(action)[:80].replace("\n", " ")
                    print(
                        f"[STEP {step}] | {prev_ob_short} || "
                        f"Action: {action_short.ljust(25)} || "
                        f"Reward: {reward}, Score: {score}"
                    )

                    if done:
                        output.write(
                            f"\nEpisode finished at step {step}. Final score: {score}\n"
                        )
                        break

                if not done:
                    output.write(
                        f"\nStep limit ({self.args.env_step_limit}) reached. "
                        f"Final score: {score}\n"
                    )

                agent.end_episode(state=ob, score=score)

        finally:
            if hasattr(env, "close"):
                env.close()

        return score, log_file_path
