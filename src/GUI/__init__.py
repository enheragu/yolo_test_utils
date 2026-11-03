
# Guard the heavy GUI/PyQt6 imports so terminal-only helpers (e.g.
# GUI.scheduler_parse, used by check_test_queue.py) still import on headless
# machines (5080 workers) with no PyQt6. Non-PyQt6 import errors still raise.
try:
    from .dataset_manager import DataSetHandler
    from .train_compare_tab import TrainComparePlotter
    from .train_eval_tab import TrainEvalPlotter
    from .variance_compare_tab import VarianceComparePlotter
    from .csv_table_tab import CSVTablePlotter
except ImportError as _e:
    if "PyQt6" not in str(_e):
        raise

# Lazy import to avoid heavy dependencies from argument_parser
def __getattr__(name):
    if name == "SchedulerHandlerPlotter":
        from .scheduler_tab import SchedulerHandlerPlotter
        return SchedulerHandlerPlotter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")