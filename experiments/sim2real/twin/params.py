"""Language-selected controller schemes and bounded execution parameters.

The VLM may name a controller and request a small set of parameters. Values are
strictly typed and clamped by a whitelist before any controller is constructed;
no language output can reach joints or socket calls through this module.
"""
CONTROLLERS = ("auto", "mpc", "mppi")

DEFAULTS = {
    "auto": {"horizon": 12, "control_hz": 20},
    "mpc": {"horizon": 12, "control_hz": 20},
    "mppi": {"horizon": 10, "control_hz": 20, "samples": 64, "temperature": 0.5},
}

ALLOWED_KEYS = {
    "auto": frozenset({"horizon", "control_hz"}),
    "mpc": frozenset({"horizon", "control_hz"}),
    "mppi": frozenset({"horizon", "control_hz", "samples", "temperature"}),
}

# Inclusive bounds. They are software configuration limits, not hardware claims.
LIMITS = {
    "horizon": (4, 24),
    "control_hz": (10, 40),
    "samples": (32, 256),
    "temperature": (0.1, 5.0),
}

INTEGER_KEYS = frozenset({"horizon", "control_hz", "samples"})
FLOAT_KEYS = frozenset({"temperature"})


def _number(key, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"控制参数 {key} 必须是数字")
    if key in INTEGER_KEYS:
        if not isinstance(value, int):
            raise ValueError(f"控制参数 {key} 必须是整数")
        value = int(value)
    else:
        value = float(value)
    if not (float("-inf") < float(value) < float("inf")):
        raise ValueError(f"控制参数 {key} 必须有限")
    low, high = LIMITS[key]
    if key == "horizon" and not 4 <= value <= 24:
        raise ValueError(f"控制参数 {key} 超出范围 {low}..{high}")
    elif key != "horizon" and not low <= value <= high:
        raise ValueError(f"控制参数 {key} 超出范围 {low}..{high}")
    return value


def validate_params(controller, params):
    """Return a normalized copy or raise ValueError. Never mutates the input."""
    if controller not in CONTROLLERS:
        raise ValueError("未知控制方案")
    if not isinstance(params, dict):
        raise ValueError("控制参数必须是对象")
    allowed = ALLOWED_KEYS[controller]
    clean = {}
    for key, value in params.items():
        if key not in allowed:
            raise ValueError(f"控制方案 {controller} 不支持参数 {key}")
        clean[key] = _number(key, value)
    if "horizon" in clean:
        if controller == "mppi":
            if not 4 <= clean["horizon"] <= 20:
                raise ValueError("MPPI horizon 超出范围 4..20")
        elif not 6 <= clean["horizon"] <= 24:
            raise ValueError("MPC horizon 超出范围 6..24")
    hz = clean.get("control_hz", DEFAULTS["mpc" if controller != "mppi" else "mppi"]["control_hz"])
    horizon = clean.get("horizon", DEFAULTS["mpc" if controller != "mppi" else "mppi"]["horizon"])
    # If only the frequency was stated, resolve() grows the default window to
    # keep at least 0.6 s of prediction. Otherwise check the stated pair.
    auto_horizon = "control_hz" in clean and "horizon" not in clean and controller in ("auto", "mpc")
    if not auto_horizon:
        span = horizon / hz
        if controller in ("auto", "mpc") and span < 0.5 - 1e-9:
            raise ValueError("MPC 预测时域至少需要 0.5 秒，请增大窗口或降低频率")
        if controller == "mppi" and span < 0.15 - 1e-9:
            raise ValueError("MPPI 预测时域过短，请增大窗口或降低频率")
    return clean


def resolve(controller, params):
    """Resolve effective controller config with defaults filled in."""
    clean = validate_params(controller, params)
    name = "mpc" if controller == "auto" else controller
    config = {**DEFAULTS[name], **clean}
    if name == "mpc" and "control_hz" in clean and "horizon" not in clean:
        # Preserve roughly the default 0.6 s prediction span at higher rates.
        minimum = int(-(-int(clean["control_hz"]) * 3 // 5))  # ceil(0.6 * hz)
        config["horizon"] = max(config["horizon"], minimum)
    config["name"] = name
    config["step"] = 1.0 / config["control_hz"]
    return config


def describe(controller, params):
    if controller == "auto" and not params:
        return ""
    parts = []
    if controller != "auto":
        parts.append(controller.upper())
    parts.extend(f"{key}={value}" for key, value in sorted(params.items()))
    return "控制 " + " ".join(parts) if parts else ""
