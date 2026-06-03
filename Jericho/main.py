import os
import argparse
from src.evaluation import GameEvaluator

try:
    from debug_fix import setup_multiprocessing_for_debug
except ImportError:
    def setup_multiprocessing_for_debug():
        pass  # No-op if debug_fix module is not available


def parse_args():
    parser = argparse.ArgumentParser()


    parser.add_argument("--benchmark", type=str, default="jericho",
                    choices=["jericho", "alfworld", "sciworld"])
    
    parser.add_argument("--alfworld_config", type=str, default=None)
    parser.add_argument("--alfworld_split", type=str, default="eval_out_of_distribution")

    parser.add_argument(
        "--alfworld_task_manifest",
        type=str,
        default=None,
        help=(
            "Path to a JSON file with deterministic ALFWorld game_file order. "
            "If the file exists, it is loaded. If it does not exist, it is created."
        ),
    )

    parser.add_argument(
        "--rebuild_alfworld_task_manifest",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Rebuild ALFWorld task manifest even if it already exists.",
    )
        
    # Game
    parser.add_argument('--rom_path', default='jericho-games/', type=str, help="Path to the directory containing game ROMs.")
    parser.add_argument('--game_name', default='library', type=str, help="Name of the game to play (e.g., 'zork1', 'library').")

    parser.add_argument('--output_path', default='output', type=str, help="Base directory for all output, logs, and outputs.") 
    parser.add_argument('--env_step_limit', default=40, type=int, help="Maximum number of steps per game episode.")
    parser.add_argument('--seed', default=0, type=int, help="Random seed for reproducibility. If None, a random seed is used.")

    # LLM
    parser.add_argument('--llm_model', default='google/gemini-2.5-flash-preview-09-2025', type=str, help="LLM model for the game-playing agent.")

    parser.add_argument('--top_actions', default=3, type=int, help="Number of potential action.")
    parser.add_argument('--llm_temperature', default=0.8, type=float, help="Temperature for the agent's LLM.")
    parser.add_argument('--max_memory', default=30, type=int, help="Maximum number of past states to keep in memory for the agent.")
    parser.add_argument('--gamma', default=0.1, type=float, help="Discount factor for computing returns in cross-episode memory.")
    parser.add_argument('--max_trajectory_window', default=5, type=int, help="Maximum window size for trajectory comparison (uses sliding window for longer trajectories).")
    parser.add_argument('--exploration_rate', default=0.1, type=float, help="Exploration rate parameter for adjusting confidence calculation in action selection.")
    parser.add_argument('--use_history_prompt', default=True, action=argparse.BooleanOptionalAction, help="Use history-based prompt generation that compares with top-scoring episodes (recommended).")

    parser.add_argument(
        '--action_max_tokens',
        default=512,
        type=int,
        help='Maximum output tokens for action generation.'
    )
    parser.add_argument(
        '--eval_traj_max_tokens',
        default=768,
        type=int,
        help='Maximum output tokens for trajectory evaluation.'
    )

    # Debug options
    parser.add_argument('--debug_info', default=False, action=argparse.BooleanOptionalAction, help='Print detailed info updates during game episodes.')
    parser.add_argument('--track_valid_changes', default=False, action=argparse.BooleanOptionalAction, help='Track valid action changes (if applicable).')

    # Evaluation parameters
    parser.add_argument('--agent_type', type=str, default='memory', choices=['memory', 'our', 'naive', 'awm'], help='Method to evaluate.')

    parser.add_argument('--eval_runs', type=int, default=50, help='Number of episodes to run for statistical evaluation. For ALFWorld, set -1 to run the full selected split.')
    parser.add_argument(
        '--repeat',
        type=int,
        default=5,
        help=(
            'For ALFWorld WebArena-style evaluation: number of consecutive '
            'attempts for each task. Memory is not cleared between attempts or tasks.'
        ),
    )
    parser.add_argument('--evol_temperature', default=0.8, type=float, help="Temperature for the evolutionary's LLM.")

    # Memory agent parameters
    parser.add_argument('--retrieval_top_k', type=int, default=10, help='Number of top-k most similar trajectories to retrieve from cross-episode memory.')
    parser.add_argument('--retrieval_threshold', type=float, default=0.75, help='Similarity threshold for retrieving relevant history entries.')

    # Evolutionary parameters (used by EvolutionaryPrompter and for 'evolved' evaluation)
    parser.add_argument('--evolution_llm_model', default='google/gemini-2.5-flash-preview-09-2025', type=str, help='LLM model for the evolutionary operator.')
    parser.add_argument('--exploration_constant', default=1.0, type=float, help='Exploration constant for UCB calculation in tree-based agent.')
    parser.add_argument('--depth_constant', default=0.8, type=float, help='Decay factor of exploration term in tree-based agent.')

    parser.add_argument('--freeze_on_win', default=True, action=argparse.BooleanOptionalAction,
                    help='Once any node reaches win_freeze_threshold, stop exploration and reuse the best prompt thereafter.')
    parser.add_argument('--win_freeze_threshold', type=int, default=0,
                    help='Score threshold to freeze on win (e.g., 310 for detective). 0 disables freezing.')
    parser.add_argument('--force_best_after_drop', default=True, action=argparse.BooleanOptionalAction,
                    help='If the last episode score drops far below best, force exploiting the best prompt next episode.')
    parser.add_argument('--drop_threshold', type=int, default=50,
                    help='Score drop margin vs best to trigger forced exploit.')

    # Cross-episode memory toggle (few-shot positives + negative contrast during evolution)
    parser.add_argument('--enable_cross_mem', default=True, action=argparse.BooleanOptionalAction,
                    help='Enable cross-episode memory: store successful/failed snippets across episodes, few-shot retrieval, and negative-contrast evolution.')

    # Guiding prompt update control
    parser.add_argument('--update_guiding_prompt', default=False, action=argparse.BooleanOptionalAction,
                    help='Enable automatic guiding prompt updates at the end of each episode based on performance.')

    # Valid actions control
    parser.add_argument('--use_valid_actions', default=True, action=argparse.BooleanOptionalAction,
                    help='Provide the list of valid actions from the game environment to the agent.')

    # Confidence mode control
    parser.add_argument('--confidence_mode', type=str, default='verbalized', choices=['logit', 'verbalized'],
                    help='Mode for confidence calculation: "logit" extracts logprobs (OpenAI only), "verbalized" asks model for explicit confidence percentages (works with all models).')

    # Evaluation LLM model (for step scoring)
    parser.add_argument('--eval_llm_model', type=str, default='google/gemini-2.5-flash-preview-09-2025',
                    help='LLM model for evaluating step scores in cross-episode memory.')

    # Reward assignment mode for cross-episode memory.
    parser.add_argument(
        '--reward_mode',
        type=str,
        default='llm',
        choices=['llm', 'terminal_only'],
        help=(
            'How to assign per-step memory rewards: '
            'llm = use LLM step-wise scoring; '
            'terminal_only = put only the final episode reward on the last action '
            'and let retrieval compute discounted returns.'
        ),
    )
    parser.add_argument(
        '--use_env_reward_fallback',
        default=True,
        action=argparse.BooleanOptionalAction,
        help=(
            'If enabled, when the selected per-step reward is zero, '
            'fall back to the environment reward for this step. '
            'Use --no-use_env_reward_fallback for pure LLM/terminal rewards.'
        ),
    )
    parser.add_argument(
        '--terminal_step_penalty',
        type=float,
        default=0.0,
        help=(
            'Non-negative linear penalty coefficient used only with '
            '--reward_mode terminal_only. A value of 0 disables the penalty. '
            'At retrieval, return for step j becomes: discounted_return_j '
            '- terminal_step_penalty * number_of_later_actions.'
        ),
    )

    args = parser.parse_args()

    if args.terminal_step_penalty < 0:
        parser.error('--terminal_step_penalty must be >= 0.')

    if args.terminal_step_penalty > 0 and args.reward_mode != 'terminal_only':
        parser.error(
            '--terminal_step_penalty > 0 is supported only with '
            '--reward_mode terminal_only.'
        )

    return args


if __name__ == "__main__":
    setup_multiprocessing_for_debug()
    
    args = parse_args()
    os.makedirs(args.output_path, exist_ok=True)
    
    evaluator = GameEvaluator(args)
    results = evaluator.run_evaluation()
    
    # Exit with appropriate code
    if results.get("success", False):
        print("Evaluation completed successfully!")
        exit(0)
    else:
        print("Evaluation failed!")
        exit(1)
