def extract_think_and_action(
        path: str,
        filter_scroll_noop: bool = False,
        handle_incomplete: bool = True,
    ):
        print(
            "Warning: workflow_utils.py not found; "
            "falling back to empty experiment.log trajectory parser."
        )
        return [], []
