import os
import re
import copy
import json
import random

from typing import Any, Dict, List, Mapping, Optional, Tuple


def _get_alfworld_env_cls(env_type: str):
    if env_type != "AlfredTWEnv":
        raise ValueError(
            f"Only text-only AlfredTWEnv is supported, got: {env_type}"
        )

    try:
        # Newer ALFWorld versions.
        from alfworld.agents.environment import get_environment
        return get_environment(env_type)
    except ImportError:
        # ALFWorld 0.3.5.
        from alfworld.agents.environment.alfred_tw_env import AlfredTWEnv
        return AlfredTWEnv


class ALFWorldEnvWrapper:
    """
    A thin compatibility wrapper that makes ALFWorld TextWorld environment look
    like the JerichoEnv wrapper used by the JitRL Jericho branch.

    Unified interface expected by Jericho/src/evaluation.py:

        ob, info = env.reset()
        ob, reward, done, info = env.step(action)

    The returned 'ob' is task-conditioned:

        Task: <task description>
        Observation: <current observation without duplicated task line>

    The returned `info` always contains at least:

        info["score"]      : cumulative score estimate
        info["valid"]      : list[str] of admissible actions
        info["look"]       : raw observation text without duplicated task line
        info["raw_ob"]     : same as "look", kept for explicit downstream use
        info["inv"]        : inventory text if available, otherwise ""
        info["task_desc"]  : current ALFWorld task description

    Notes:
    - We intentionally do NOT query inventory by executing an "inventory" action,
      because that would consume an environment step and change the trajectory.
    - We intentionally do NOT expose privileged expert information, gold actions,
      or goal-progress fields to the agent.
    """

    TASK_MARKER = "Your task is to:"

    SPLIT_ALIASES = {
        "train": "train",
        "training": "train",

        "eval_in_distribution": "eval_in_distribution",
        "eval_id": "eval_in_distribution",
        "valid_seen": "eval_in_distribution",
        "seen": "eval_in_distribution",

        "eval_out_of_distribution": "eval_out_of_distribution",
        "eval_ood": "eval_out_of_distribution",
        "valid_unseen": "eval_out_of_distribution",
        "unseen": "eval_out_of_distribution",
    }

    def __init__(
        self,
        config_path: str,
        split: str = "eval_out_of_distribution",
        seed: Optional[int] = None,
        step_limit: int = 50,
        batch_size: int = 1,
        force_text_env: bool = True,
        task_manifest_path: Optional[str] = None,
        rebuild_task_manifest: bool = False,
    ) -> None:
        if batch_size != 1:
            raise ValueError(
                "ALFWorldEnvWrapper currently supports only batch_size=1. "
                "JitRL Jericho evaluation loop is single-episode/single-env."
            )

        self.config_path = config_path
        self.split = self._normalize_split(split)
        self.seed = seed
        self.step_limit = int(step_limit)
        self.batch_size = batch_size
        self.force_text_env = force_text_env

        self.task_manifest_path = task_manifest_path
        self.rebuild_task_manifest = bool(rebuild_task_manifest)

        self.rng = random.Random(seed)

        self.env = None
        self.alfworld_env = None
        self.num_games = None

        self.task_desc = ""
        self.last_score = 0.0
        self.step_count = 0
        self.last_valid_actions: List[str] = []
        self.last_action: Optional[str] = None

        self.config = self._load_config(config_path)

        # Make runs more reproducible if ALFWorld uses this config field.
        if seed is not None:
            self.config.setdefault("general", {})
            self.config["general"]["random_seed"] = int(seed)

        self.config.setdefault("env", {})

        if force_text_env:
            # We need admissible_commands for the JitRL action-scoring path.
            # ALFWorld docs note that admissible_commands are not available for AlfredThorEnv.
            self.config["env"]["type"] = "AlfredTWEnv"

        env_type = self.config["env"].get("type", "AlfredTWEnv")
        if env_type != "AlfredTWEnv":
            raise ValueError(
                f"ALFWorldEnvWrapper requires env.type='AlfredTWEnv', got {env_type!r}. "
                "Use text-only ALFWorld for the first JitRL port."
            )

        # try:
        #     from alfworld.agents.environment import get_environment
        # except ImportError as exc:
        #     raise ImportError(
        #         "Cannot import ALFWorld. Install text-only ALFWorld first:\n"
        #         "    pip install alfworld\n"
        #         "    alfworld-download\n"
        #         "or, from source:\n"
        #         "    pip install -e ."
        #     ) from exc

        # self.alfworld_env = get_environment(env_type)(
        #     self.config,
        #     train_eval=self.split,
        # )
        env_cls = _get_alfworld_env_cls(env_type)
        self.env_cls = env_cls

        self.alfworld_env = env_cls(self.config, train_eval=self.split)

        raw_num_games = getattr(self.alfworld_env, "num_games", None)

        self.all_game_files = self._load_or_build_task_manifest()

        if self.all_game_files:
            self.total_num_games = len(self.all_game_files)
        else:
            self.total_num_games = raw_num_games

        self.num_games = self.total_num_games
        self.current_game_file: Optional[str] = None

        print(f"[ALFWorld] Loaded {self.get_num_games()} tasks for split={self.split}")
        if self.all_game_files:
            print("[ALFWorld] First manifest entries:")
            for i, path in enumerate(self.all_game_files[:5]):
                print(f"  [{i}] {path}")

        self.env = self.alfworld_env.init_env(batch_size=1)
        self.reset_count = 0


    def _extract_game_files(self, alfworld_env) -> List[str]:
        """
        Extract ALFWorld game files from the underlying env, if exposed.

        Important:
        - We only trust `game_files`.
        - We do not use generic attrs like `games`, because they may contain
        objects rather than file paths.
        - This method returns a cleaned, deterministically sorted list only for
        manifest creation. Loading an existing manifest preserves its order.
        """
        value = getattr(alfworld_env, "game_files", None)

        if not isinstance(value, (list, tuple)):
            return []

        return self._clean_game_files(value, sort=True)


    def _default_task_manifest_path(self) -> str:
        """
        Default manifest path next to the ALFWorld config.

        This path is intentionally outside timestamped output dirs, so task order
        stays fixed across different experiment runs.
        """
        config_dir = os.path.dirname(os.path.abspath(self.config_path))
        return os.path.join(config_dir, f"alfworld_{self.split}_task_manifest.json")


    def _normalize_game_file_path(self, path: str) -> str:
        return os.path.abspath(os.path.expanduser(os.path.expandvars(str(path))))


    def _task_sort_key(self, game_file: str) -> str:
        """
        Stable sort key independent of absolute ALFWORLD_DATA location when possible.
        """
        game_file = self._normalize_game_file_path(game_file)

        try:
            data_path = self._normalize_game_file_path(self._split_data_path())
            return os.path.relpath(game_file, data_path)
        except Exception:
            return game_file


    def _clean_game_files(self, game_files: List[str], sort: bool) -> List[str]:
        """
        Normalize, validate and deduplicate game file paths.

        sort=True:
            used only when building a new manifest.

        sort=False:
            used when loading an existing manifest; preserves the saved order.
        """
        cleaned = []
        seen = set()

        for path in game_files or []:
            path = self._normalize_game_file_path(path)

            if path in seen:
                continue

            if os.path.basename(path) != "game.tw-pddl":
                continue

            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"ALFWorld manifest contains missing game file: {path}"
                )

            seen.add(path)
            cleaned.append(path)

        if sort:
            cleaned = sorted(cleaned, key=self._task_sort_key)

        return cleaned


    def _load_task_manifest(self, manifest_path: str) -> List[str]:
        manifest_path = self._normalize_game_file_path(manifest_path)

        with open(manifest_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        if isinstance(payload, dict):
            manifest_split = payload.get("split")
            if manifest_split and manifest_split != self.split:
                raise ValueError(
                    f"Manifest split mismatch: manifest has {manifest_split!r}, "
                    f"current split is {self.split!r}. Manifest: {manifest_path}"
                )

            game_files = payload.get("game_files", [])
        elif isinstance(payload, list):
            # Backward-compatible simple format.
            game_files = payload
        else:
            raise ValueError(
                f"Invalid ALFWorld task manifest format: {type(payload)}"
            )

        # Important: preserve saved order.
        game_files = self._clean_game_files(game_files, sort=False)

        if not game_files:
            raise RuntimeError(
                f"ALFWorld task manifest is empty or invalid: {manifest_path}"
            )

        return game_files


    def _save_task_manifest(self, manifest_path: str, game_files: List[str]) -> None:
        manifest_path = self._normalize_game_file_path(manifest_path)
        os.makedirs(os.path.dirname(manifest_path), exist_ok=True)

        payload = {
            "split": self.split,
            "config_path": os.path.abspath(os.path.expanduser(os.path.expandvars(self.config_path))),
            "num_games": len(game_files),
            "game_files": game_files,
        }

        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

        print(f"[ALFWorld] Saved deterministic task manifest: {manifest_path}")


    def _load_or_build_task_manifest(self) -> List[str]:
        manifest_path = self.task_manifest_path or self._default_task_manifest_path()
        manifest_path = self._normalize_game_file_path(manifest_path)

        if os.path.exists(manifest_path) and not self.rebuild_task_manifest:
            game_files = self._load_task_manifest(manifest_path)
            print(f"[ALFWorld] Loaded task manifest: {manifest_path}")
            return game_files

        game_files = self._extract_game_files(self.alfworld_env)

        if not game_files:
            game_files = self._scan_game_files_from_config()

        game_files = self._clean_game_files(game_files, sort=True)

        if not game_files:
            raise RuntimeError(
                "Could not collect ALFWorld game files for deterministic task order."
            )

        self._save_task_manifest(manifest_path, game_files)
        return game_files


    def _split_data_path(self) -> str:
        dataset_cfg = self.config.get("dataset", {})

        if self.split == "train":
            key = "data_path"
        elif self.split == "eval_in_distribution":
            key = "eval_id_data_path"
        elif self.split == "eval_out_of_distribution":
            key = "eval_ood_data_path"
        else:
            raise ValueError(f"Unsupported ALFWorld split: {self.split}")

        data_path = dataset_cfg.get(key)
        if not data_path:
            raise ValueError(f"Missing dataset.{key} in ALFWorld config.")

        return os.path.expanduser(os.path.expandvars(str(data_path)))


    def _scan_game_files_from_config(self) -> List[str]:
        """
        Fallback deterministic scanner for ALFWorld game.tw-pddl files.

        Mirrors the important parts of AlfredTWEnv.collect_game_files:
        - uses selected split data path;
        - respects env.task_types;
        - skips movable/Sliced trajectories;
        - keeps only existing solvable game.tw-pddl files.
        """
        task_type_names = {
            1: "pick_and_place_simple",
            2: "look_at_obj_in_light",
            3: "pick_clean_then_place_in_recep",
            4: "pick_heat_then_place_in_recep",
            5: "pick_cool_then_place_in_recep",
            6: "pick_two_obj_and_place",
        }

        data_path = self._split_data_path()
        if not os.path.isdir(data_path):
            raise FileNotFoundError(f"ALFWorld data path does not exist: {data_path}")

        task_type_ids = self.config.get("env", {}).get("task_types", [])
        allowed_task_types = {
            task_type_names[task_type_id]
            for task_type_id in task_type_ids
            if task_type_id in task_type_names
        }

        game_files = []

        for root, _, files in os.walk(data_path, topdown=False):
            if "traj_data.json" not in files:
                continue

            if "movable" in root or "Sliced" in root:
                continue

            traj_path = os.path.join(root, "traj_data.json")
            game_path = os.path.join(root, "game.tw-pddl")

            if not os.path.exists(game_path):
                continue

            try:
                with open(traj_path, "r", encoding="utf-8") as f:
                    traj_data = json.load(f)

                task_type = traj_data.get("task_type")
                if allowed_task_types and task_type not in allowed_task_types:
                    continue

                with open(game_path, "r", encoding="utf-8") as f:
                    game_data = json.load(f)

                if not game_data.get("solvable", False):
                    continue

            except Exception as exc:
                print(f"[Warning] Skipping malformed ALFWorld game at {root}: {exc}")
                continue

            game_files.append(game_path)

        return self._clean_game_files(game_files, sort=True)


    def get_num_games(self) -> int:
        """
        Number of games available in the selected ALFWorld split after config filters.
        """
        if self.total_num_games is not None:
            return int(self.total_num_games)

        if self.all_game_files:
            return len(self.all_game_files)

        if self.num_games is None:
            return 0

        return int(self.num_games)

    # ---------------------------------------------------------------------
    # Public API expected by evaluation.py
    # ---------------------------------------------------------------------


    def _rebuild_env(self, game_file: Optional[str] = None) -> None:
        """
        Rebuild underlying ALFWorld env.

        If game_file is provided, restrict the environment to that single game.
        This lets us repeat exactly the same ALFWorld task several times.
        """
        if self.env is not None and hasattr(self.env, "close"):
            self.env.close()

        self.alfworld_env = self.env_cls(self.config, train_eval=self.split)

        if game_file is not None:
            game_file = self._normalize_game_file_path(game_file)

            if not os.path.exists(game_file):
                raise FileNotFoundError(f"ALFWorld game file does not exist: {game_file}")

            if hasattr(self.alfworld_env, "game_files"):
                self.alfworld_env.game_files = [game_file]
            else:
                raise RuntimeError(
                    "Cannot repeat a specific ALFWorld task: "
                    "underlying AlfredTWEnv does not expose `game_files`."
                )

            if hasattr(self.alfworld_env, "num_games"):
                self.alfworld_env.num_games = 1

            self.current_game_file = game_file
            self.num_games = 1
        else:
            self.current_game_file = None
            self.num_games = getattr(self.alfworld_env, "num_games", self.total_num_games)

        self.env = self.alfworld_env.init_env(batch_size=1)


    def reset_to_task_index(self, task_index: int) -> Tuple[str, Dict[str, Any]]:
        """
        Reset to a specific task index in the selected ALFWorld split.

        This is needed for WebArena-style evaluation:
            task_i attempt_1
            task_i attempt_2
            ...
            task_i attempt_repeat

        Preferred path:
            use ALFWorld's 'game_files' list and rebuild env with a single game.

        Fallback:
            rebuild full env and advance reset() task_index + 1 times.
            This is slower but avoids relying on extra internals.
        """
        task_index = int(task_index)
        num_games = self.get_num_games()

        if task_index < 0 or task_index >= num_games:
            raise IndexError(
                f"ALFWorld task_index={task_index} is out of range for split "
                f"with {num_games} games."
            )

        if not self.all_game_files:
            raise RuntimeError(
                "ALFWorld game files were not collected. "
                "Cannot run WebArena-style repeat by task index safely."
            )

        game_file = self.all_game_files[task_index]
        print(f"[ALFWorld] reset_to_task_index={task_index}, game_file={game_file}")

        self._rebuild_env(game_file=game_file)
        return self.reset()


    def reset(self) -> Tuple[str, Dict[str, Any]]:
        self.step_count = 0
        self.last_score = 0.0
        self.last_action = None
        self.last_valid_actions = []
        self.task_desc = ""
        self.reset_count += 1

        obs, info = self.env.reset()

        raw_full_ob = self._first(obs, default="")
        task_desc, raw_ob = self._split_task_and_observation(raw_full_ob)

        if task_desc:
            self.task_desc = task_desc
        else:
            # Fallback for possible ALFWorld versions/wrappers that expose
            # objective/task_desc in info.
            info_one = self._unbatch_info(info)
            self.task_desc = self._safe_str(
                info_one.get("objective")
                or info_one.get("task_desc")
                or info_one.get("task")
                or ""
            )

        score = self._extract_score_from_info(info, default=0.0)
        self.last_score = score

        wrapped_info = self._build_info(
            info=info,
            raw_ob=raw_ob,
            score=score,
            done=False,
            reward=0.0,
        )

        ob = self._format_task_conditioned_observation(
            task_desc=self.task_desc,
            observation=raw_ob,
        )
        return ob, wrapped_info

    def step(self, action: str) -> Tuple[str, float, bool, Dict[str, Any]]:
        if self.env is None:
            raise RuntimeError("ALFWorld environment is not initialized.")

        action = self._normalize_action(action)
        self.last_action = action

        obs, scores, dones, info = self.env.step([action])
        self.step_count += 1

        raw_full_ob = self._first(obs, default="")
        task_desc, raw_ob = self._split_task_and_observation(raw_full_ob)
        if task_desc:
            # Usually the task appears only at reset, but keep this robust.
            self.task_desc = task_desc

        score = self._to_float(self._first(scores, default=self.last_score), default=self.last_score)

        # ALFWorld/TextWorld scores are normally cumulative game scores.
        # JitRL's evaluation loop expects both step reward and cumulative score,
        # so we expose reward as delta score.
        reward = score - self.last_score
        self.last_score = score

        done = bool(self._first(dones, default=False))
        if self.step_limit > 0 and self.step_count >= self.step_limit:
            done = True

        wrapped_info = self._build_info(
            info=info,
            raw_ob=raw_ob,
            score=score,
            done=done,
            reward=reward,
        )

        ob = self._format_task_conditioned_observation(
            task_desc=self.task_desc,
            observation=raw_ob,
        )
        return ob, reward, done, wrapped_info

    def close(self) -> None:
        if self.env is not None and hasattr(self.env, "close"):
            self.env.close()

    # ---------------------------------------------------------------------
    # Config loading
    # ---------------------------------------------------------------------

    @classmethod
    def _load_config(cls, config_path: str) -> Dict[str, Any]:
        if not config_path:
            raise ValueError("config_path must be provided for ALFWorldEnvWrapper.")

        config_path = os.path.expanduser(os.path.expandvars(config_path))
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"ALFWorld config file not found: {config_path}")

        try:
            import yaml
        except ImportError as exc:
            raise ImportError(
                "PyYAML is required to load ALFWorld YAML config. "
                "Install it with: pip install pyyaml"
            ) from exc

        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        if not isinstance(config, dict):
            raise ValueError(f"ALFWorld config must be a YAML mapping, got: {type(config)}")

        # Work on a deep copy and expand $ALFWORLD_DATA / ~ in string fields.
        config = copy.deepcopy(config)
        return cls._expand_paths(config)

    @classmethod
    def _expand_paths(cls, obj: Any) -> Any:
        if isinstance(obj, str):
            return os.path.expanduser(os.path.expandvars(obj))
        if isinstance(obj, list):
            return [cls._expand_paths(x) for x in obj]
        if isinstance(obj, tuple):
            return tuple(cls._expand_paths(x) for x in obj)
        if isinstance(obj, dict):
            return {k: cls._expand_paths(v) for k, v in obj.items()}
        return obj

    @classmethod
    def _normalize_split(cls, split: str) -> str:
        normalized = cls.SPLIT_ALIASES.get(str(split).strip())
        if normalized is None:
            valid = ", ".join(sorted(cls.SPLIT_ALIASES))
            raise ValueError(
                f"Unsupported ALFWorld split {split!r}. "
                f"Known aliases: {valid}"
            )
        return normalized

    # ---------------------------------------------------------------------
    # Observation and info formatting
    # ---------------------------------------------------------------------

    def _build_info(
        self,
        info: Mapping[str, Any],
        raw_ob: str,
        score: float,
        done: bool,
        reward: float,
    ) -> Dict[str, Any]:
        info_one = self._unbatch_info(info)

        valid_actions = self._extract_valid_actions(info_one)
        self.last_valid_actions = valid_actions

        inv = self._extract_inventory(info_one)

        won = bool(info_one.get("won", False))
        lost = bool(info_one.get("lost", False))

        # Some wrappers expose success only through `won`.
        # Do not overwrite a positive score, but make terminal success explicit.
        if won and score <= 0.0:
            score = 1.0

        game_file = (
            self.current_game_file
            or self._safe_str(info_one.get("extra.gamefile", ""))
            or self._safe_str(info_one.get("gamefile", ""))
        )

        return {
            "score": score,
            "reward": reward,
            "done": done,
            "valid": valid_actions,
            "admissible_commands": valid_actions,

            "look": raw_ob,
            "raw_ob": raw_ob,
            "inv": inv,

            "task_desc": self.task_desc,
            "game_file": game_file,
            "last_action": self.last_action,
            "step": self.step_count,

            "won": won,
            "lost": lost,

            "reset_count": self.reset_count,
        }

    def _format_task_conditioned_observation(
        self,
        task_desc: str,
        observation: str,
    ) -> str:
        task_desc = self._safe_str(task_desc).strip()
        observation = self._safe_str(observation).strip()

        if task_desc and observation:
            return f"Task: {task_desc}\nObservation: {observation}"
        if task_desc:
            return f"Task: {task_desc}"
        return observation

    def _split_task_and_observation(self, observation: Any) -> Tuple[str, str]:
        """
        Extract task from the standard ALFWorld line:

            Your task is to: ...

        and remove this line from observation to avoid duplicating the goal in
        task-conditioned `ob`.

        Returns:
            task_desc, observation_without_task_line
        """
        text = self._safe_str(observation).strip()
        if not text:
            return "", ""

        lines = text.splitlines()
        task_desc = ""
        kept_lines: List[str] = []

        marker_lower = self.TASK_MARKER.lower()

        for line in lines:
            if marker_lower in line.lower():
                before, marker, after = line.partition(self.TASK_MARKER)
                if not marker:
                    # Case-insensitive fallback.
                    match = re.search(
                        re.escape(self.TASK_MARKER),
                        line,
                        flags=re.IGNORECASE,
                    )
                    if match:
                        after = line[match.end():]
                    else:
                        kept_lines.append(line)
                        continue

                candidate_task = after.strip()
                if candidate_task:
                    task_desc = candidate_task

                # Keep text before the marker only if it contains meaningful
                # non-banner content. Usually it is empty.
                before = before.strip()
                if before:
                    kept_lines.append(before)
            else:
                kept_lines.append(line)

        # If line-based extraction failed, try a broader regex.
        if not task_desc:
            match = re.search(
                r"Your task is to:\s*(.*?)(?:\n\s*\n|$)",
                text,
                flags=re.IGNORECASE | re.DOTALL,
            )
            if match:
                task_desc = " ".join(match.group(1).split()).strip()
                text_wo_task = (
                    text[: match.start()] + text[match.end():]
                ).strip()
                return task_desc, text_wo_task

        cleaned_ob = "\n".join(kept_lines).strip()

        # Avoid leading empty/banner fragments after removing the task line.
        cleaned_ob = re.sub(r"\n{3,}", "\n\n", cleaned_ob).strip()

        return task_desc, cleaned_ob

    def _extract_valid_actions(self, info: Mapping[str, Any]) -> List[str]:
        candidates = (
            info.get("valid")
            or info.get("admissible_commands")
            or info.get("admissible")
            or []
        )

        # After _unbatch_info, candidates should normally be list[str].
        # Be defensive in case it is still [[...]].
        if (
            isinstance(candidates, (list, tuple))
            and len(candidates) == 1
            and isinstance(candidates[0], (list, tuple))
        ):
            candidates = candidates[0]

        if not isinstance(candidates, (list, tuple)):
            return []

        valid_actions: List[str] = []
        seen = set()

        for action in candidates:
            action_str = self._safe_str(action).strip()
            if not action_str:
                continue
            if action_str in seen:
                continue
            seen.add(action_str)
            valid_actions.append(action_str)

        return valid_actions

    def _extract_inventory(self, info: Mapping[str, Any]) -> str:
        inventory = (
            info.get("inv")
            or info.get("inventory")
            or info.get("carrying")
            or ""
        )
        inventory = self._first(inventory, default="")
        return self._safe_str(inventory).strip()

    def _extract_score_from_info(
        self,
        info: Mapping[str, Any],
        default: float = 0.0,
    ) -> float:
        info_one = self._unbatch_info(info)
        score = (
            info_one.get("score")
            or info_one.get("scores")
            or info_one.get("points")
            or default
        )
        return self._to_float(score, default=default)

    # ---------------------------------------------------------------------
    # Small utilities
    # ---------------------------------------------------------------------

    @staticmethod
    def _unbatch_info(info: Mapping[str, Any]) -> Dict[str, Any]:
        if not isinstance(info, Mapping):
            return {}

        result: Dict[str, Any] = {}
        for key, value in info.items():
            result[key] = ALFWorldEnvWrapper._first(value, default=value)
        return result

    @staticmethod
    def _first(value: Any, default: Any = None) -> Any:
        if isinstance(value, (list, tuple)):
            if len(value) == 0:
                return default
            return value[0]
        return value

    @staticmethod
    def _safe_str(value: Any) -> str:
        if value is None:
            return ""
        return str(value)

    @staticmethod
    def _to_float(value: Any, default: float = 0.0) -> float:
        try:
            # Handles Python scalars and numpy scalar-like objects.
            return float(value)
        except (TypeError, ValueError):
            return float(default)

    @staticmethod
    def _normalize_action(action: Any) -> str:
        if action is None:
            return ""
        return str(action).strip()
