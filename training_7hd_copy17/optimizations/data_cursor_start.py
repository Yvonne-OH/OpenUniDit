"""Separate a new dataset's progress from the inherited model's global step."""


def parse_data_cursor_start(value="auto"):
    if value == "auto":
        return "auto"
    if type(value) is int and value == 0:
        return 0
    raise ValueError("training.data_cursor_start must be 'auto' or integer 0")


def configure_data_cursor_start(engine, training_cfg, step):
    """Return the global-step origin for the current dataset's epoch budget.

    0 starts at the new dataset's beginning once. After a checkpoint is saved
    in this output, its origin/cursor win on restart even when YAML still says 0.
    External checkpoint origins never define this output's new dataset phase.
    """
    mode = parse_data_cursor_start(training_cfg.get("data_cursor_start", "auto"))
    own = bool(getattr(engine, "giga_resume_from_output", False))
    cursor = getattr(engine, "giga_data_cursor", None)
    origin = cursor.get("data_origin_step") if own and isinstance(cursor, dict) else None
    if origin is not None:
        if type(origin) is not int or not 0 <= origin <= step:
            raise ValueError(f"Invalid checkpoint data_origin_step={origin!r} at step={step}")
        engine.giga_data_origin_step = origin
        return origin
    if mode == 0:
        if own and step:
            raise ValueError(
                "data_cursor_start=0 cannot reset an existing output checkpoint without a data origin; "
                "use a new output for a new dataset phase, or use auto to continue the existing run")
        engine.giga_data_origin_step = int(step)
        engine.giga_data_cursor = None
        engine.giga_ready_resume_state = None
        return int(step)
    # The missing option and explicit auto preserve the legacy schedule/cursor.
    engine.giga_data_origin_step = None
    return 0


def stamp_data_origin(engine):
    origin = getattr(engine, "giga_data_origin_step", None)
    if origin is not None:
        if not isinstance(engine.giga_data_cursor, dict):
            raise ValueError("Cannot checkpoint data origin without a data cursor")
        engine.giga_data_cursor = dict(engine.giga_data_cursor, data_origin_step=origin)


def dataset_max_steps(steps_per_epoch, max_epochs, grad_accum, origin_step=0):
    if any(type(v) is not int or v <= 0 for v in (steps_per_epoch, max_epochs, grad_accum)):
        raise ValueError("Epoch length, max_epochs and gradient accumulation must be positive integers")
    if type(origin_step) is not int or origin_step < 0:
        raise ValueError("Dataset origin step must be a nonnegative integer")
    return origin_step + (steps_per_epoch * max_epochs + grad_accum - 1) // grad_accum
