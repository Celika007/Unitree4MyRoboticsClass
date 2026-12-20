"""Instantiate the language-selected low-level controller for a planning world."""
from .params import resolve


def build_controller(world, decision):
    """Build MPC or MPPI from a validated Decision. No plant or driver is touched."""
    config = resolve(decision.controller, decision.params)
    if config["name"] == "mppi":
        from .mppi import MPPI
        return MPPI(world, step=config["step"], horizon=config["horizon"],
                    samples=config["samples"], temperature=config["temperature"])
    from .mpc import MPC
    return MPC(world, step=config["step"], horizon=config["horizon"])
