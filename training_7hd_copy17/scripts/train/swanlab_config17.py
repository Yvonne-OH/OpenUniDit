"""Used by the copy17 launcher preflight and its per-rank entry point."""
import os
import stat
import yaml


def load_config(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as f:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode):
                raise ValueError
            cfg = yaml.safe_load(f)
        sl = cfg["logging"]["swanlab"]
        key = sl.pop("api_key", None)
        if sl.get("new_run_on_restart"):
            raise ValueError
        if key is not None and key != "":
            if (not isinstance(key, str) or not key.isprintable() or any(c.isspace() for c in key)
                    or stat.S_IMODE(st.st_mode) != 0o600 or st.st_nlink != 1):
                raise ValueError
            # Reject duplicate values / scalar aliases anywhere in the remaining tree.
            def check(value):
                if isinstance(value, str) and key in value:
                    raise ValueError
                if isinstance(value, dict):
                    for k,v in value.items():
                        check(k)
                        check(v)
                elif isinstance(value, (list, tuple, set)):
                    for v in value:
                        check(v)
            check(cfg)
        return cfg, key
    except Exception:
        raise ValueError("invalid copy17 configuration or unsafe permissions") from None


def training_config(path):
    cfg, inline = load_config(path)
    # The shell launches this code inside each rank. Never put an inline
    # credential into the environment of torchrun, tee, or the IB agent.
    if inline:
        os.environ["SWANLAB_API_KEY"] = inline
    key = os.environ.pop("SWANLAB_API_KEY", None)
    if not key:
        raise ValueError("copy17 requires a SwanLab credential")
    return cfg, key if os.environ.get("RANK", "0") == "0" else None
