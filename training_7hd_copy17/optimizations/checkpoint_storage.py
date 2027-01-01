"""Collective, staged checkpoint writes for synchronous DeepSpeed ZeRO-2."""
from contextlib import ExitStack
import errno
import logging
import os
from pathlib import Path
import shutil
import uuid

import torch.distributed as dist


logger = logging.getLogger("giga_exp")


def fallback_directory(output_dir, training):
    root = training.get("checkpoint_fallback_root")
    if not root:
        return None
    root = Path(root).expanduser()
    if not root.is_absolute() or root / output_dir.name == output_dir:
        raise ValueError("checkpoint_fallback_root must be an independent absolute directory")
    return root / output_dir.name


def _check_mount(path):
    # Never create a local /mnt/nfs directory on a pod missing the volume.
    if path.is_relative_to("/mnt/nfs") and not os.path.ismount("/mnt/nfs"):
        raise OSError(errno.ENODEV, "missing /mnt/nfs mount")


def _failure(exc):
    # torch.save and safetensors may surface storage errors as RuntimeError.
    while exc.__cause__ is not None:
        exc = exc.__cause__
    text = str(exc).lower()
    if isinstance(exc, OSError) or any(s in text for s in (
        "no space left", "disk quota exceeded", "read-only file system", "input/output error",
        "i/o error", "pytorchstreamwriter failed writing file", "unexpected pos ",
        "cannot be opened", "file write failed", "write(): fd ",
    )):
        return "storage"
    if text.startswith("ema ") and text.endswith("failed on at least one rank"):
        return "peer"
    return "fatal"


def collective(action):
    """Agree on the outcome before entering the next phase, including EMA."""
    result = error = None
    try:
        result = action()
    except Exception as exc:
        error = (_failure(exc), f"{type(exc).__name__}: {exc}"[:1024])
    reports = [None] * dist.get_world_size()
    dist.all_gather_object(reports, error)
    for kind in ("fatal", "storage", "peer"):
        for rank, report in enumerate(reports):
            if report and report[0] == kind:
                error_type = OSError if kind == "storage" else RuntimeError
                raise error_type(f"checkpoint rank {rank}: {report[1]}")
    return result


def save_engine(engine, directory, tag, state, *, validate=False):
    # A shard write can fail BEFORE DeepSpeed's internal barrier. Defer local
    # writer exceptions so every peer exits save_checkpoint and votes together.
    writer = engine.checkpoint_engine
    if writer.is_decoupled() or engine.zero_nvme_offload_optimizer():
        raise ValueError("checkpoint fallback requires synchronous, non-NVMe checkpoints")
    errors = []

    def defer(stack, instance, name):
        original = getattr(instance, name)

        def guarded(*args, **kwargs):
            if not errors:
                try:
                    if validate and name == "save":
                        payload = kwargs["state_dict"] if "state_dict" in kwargs else args[0]
                        if "module" in payload:
                            if (payload.get("zero2_ema") != state["zero2_ema"]
                                    or payload.get("global_steps") != state["step"]
                                    or payload.get("dp_world_size") != dist.get_world_size()
                                    or payload.get("data_cursor") is not state["data_cursor"]
                                    or "lr_scheduler" not in payload
                                    or (engine.lr_scheduler is not None and payload["lr_scheduler"] is None)
                                    or payload["module"].keys() != engine.module.state_dict().keys()):
                                raise ValueError("incomplete DS model, scheduler or cursor")
                        else:
                            optim = payload["optimizer_state_dict"]
                            if not optim["base_optimizer_state"] or not optim["single_partition_of_fp32_groups"]:
                                raise ValueError("incomplete ZeRO-2 optimizer")
                    result = original(*args, **kwargs)
                    if name == "save":
                        # Detect delayed write failures before publishing the shard.
                        path = kwargs["path"] if "path" in kwargs else args[1]
                        with open(path, "rb") as shard:
                            os.fsync(shard.fileno())
                    return result
                except Exception as exc:
                    errors.append(exc.with_traceback(None))

        if name in vars(instance):
            stack.callback(setattr, instance, name, original)
        else:
            stack.callback(delattr, instance, name)
        setattr(instance, name, guarded)

    with ExitStack() as stack:
        defer(stack, writer, "makedirs")
        defer(stack, writer, "save")
        defer(stack, engine, "_copy_recovery_script")
        saved = engine.save_checkpoint(str(directory), tag=tag, client_state=state, save_latest=False)
    if errors:
        raise errors.pop()
    if saved is False:
        raise OSError("DeepSpeed checkpoint writer returned False")


def interrupted_publish(state, tag):
    """A crash between the directory rename and latest must not mask older state."""
    intent = state / tag / ".previous-latest"
    if not intent.is_file():
        return False
    pointer = state / "latest"
    current = pointer.read_text().strip() if pointer.is_file() else ""
    return current != tag and intent.read_text() == current


def _publish(stage, destination, tag):
    """Only a fully written state directory may be discovered by resume."""
    source = stage / "checkpoints"
    target = destination / "checkpoints"
    state = target / "state"
    state.mkdir(parents=True, exist_ok=True)
    if interrupted_publish(state, tag):
        (state / tag).rename(state / (".unpublished-" + tag + "-" + uuid.uuid4().hex))
    if (state / tag).exists():
        raise ValueError(f"refusing to replace existing state {state / tag}")
    latest = source / "state" / "latest"
    with latest.open("w") as pointer:
        pointer.write(tag)
        pointer.flush()
        os.fsync(pointer.fileno())
    for name in ("ema", "weights"):
        if (source / name).is_dir():
            (target / name).mkdir(exist_ok=True)
            for path in sorted((source / name).iterdir()):
                path.replace(target / name / path.name)
    script = source / "state" / "zero_to_fp32.py"
    if script.exists():
        script.replace(state / script.name)
    if (source / "state" / tag / "export-v1.json").is_file():
        pointer = state / "latest"
        previous = pointer.read_text().strip() if pointer.is_file() else ""
        (source / "state" / tag / ".previous-latest").write_text(previous)
    (source / "state" / tag).rename(state / tag)
    try:
        latest.replace(state / "latest")
    except OSError:
        # Preserve the prior resume plan if publishing the pointer failed.
        (state / tag).rename(state / (".unpublished-" + tag + "-" + uuid.uuid4().hex))
        raise
    try:
        (state / tag / ".previous-latest").unlink(missing_ok=True)
    except OSError:
        logger.warning("CHECKPOINT_INTENT_CLEANUP_FAILED %s", tag)


def save_with_fallback(primary, training, step, write):
    """Retry the entire snapshot once on the other filesystem, on all ranks."""
    backup = fallback_directory(primary, training)
    rank = dist.get_rank()
    minimum = float(training.get("checkpoint_min_free_gib", 0))
    token = [uuid.uuid4().hex if rank == 0 else None]
    dist.broadcast_object_list(token, src=0)
    tag = f"step-{step}"
    for root in (primary, backup):
        stage = root / "checkpoints" / f".pending-{tag}-{token[0]}"

        def prepare():
            _check_mount(root)
            if rank == 0:
                root.mkdir(parents=True, exist_ok=True)
                if root == primary and minimum > 0:
                    free = shutil.disk_usage(root).free / 2**30
                    if free < minimum:
                        raise OSError(errno.ENOSPC, f"free {free:.1f} GiB < {minimum:g} GiB")
                stage.mkdir(parents=True)

        try:
            collective(prepare)
            write(root, stage)
            collective(lambda: _publish(stage, root, tag) if rank == 0 else None)
        except OSError as exc:
            if rank == 0:
                logger.error("CHECKPOINT_WRITE_FAILED %s %s: %s", tag, root, exc)
            if root == backup:
                raise RuntimeError(f"{tag} checkpoint failed on both {primary} and {backup}") from exc
            if rank == 0:
                logger.warning("CHECKPOINT_FALLBACK %s retrying on %s", tag, backup)
        else:
            if rank == 0:
                logger.info("CHECKPOINT_SAVED %s %s", tag, root)
            return root
        finally:
            if rank == 0:
                shutil.rmtree(stage, ignore_errors=True)
