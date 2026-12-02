"""Geometry choices for the 3D analysis and its reports."""

GEOMETRY_MODES = ("var", "tFix", "dFix", "seq")
THREAD_POSITION_MODES = ("variable", "fixed")
FREE_PARAMETERS = {"var": tuple(range(17)), "tFix": tuple(range(9)), "dFix": tuple(range(9, 17)),
                   "seq": tuple(range(9))}


def geometry_mode(mode=None, thread_positions=None):
    """Read both current geometry names and the original thread-only setting."""
    aliases = {"tVar": "var", "variable": "var", "fixed": "tFix"}
    if thread_positions is not None and thread_positions not in THREAD_POSITION_MODES:
        raise ValueError(f"thread_positions must be one of {THREAD_POSITION_MODES}")
    name = mode if mode is not None else (thread_positions or "var")
    name = aliases.get(name, name)
    if name not in GEOMETRY_MODES:
        raise ValueError(f"geometry mode must be one of {GEOMETRY_MODES}")
    if thread_positions is not None and ((name in ("tFix", "seq")) != (thread_positions == "fixed")):
        raise ValueError("Conflicting geometry mode and thread positions")
    return name


def saved_geometry_mode(record):
    mode = record.get("geometry_mode")
    threads = record.get("thread_positions")
    return geometry_mode(str(mode) if mode is not None else None,
                         str(threads) if threads is not None else None)
