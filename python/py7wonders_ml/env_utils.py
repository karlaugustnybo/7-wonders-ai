"""Shared helpers for constructing 7 Wonders environments with expansion flags.

The PyO3 ``SevenWondersEnv`` constructor accepts keyword arguments for each
expansion: ``leaders``, ``cities``, ``armada``, ``edifice``, ``babel``. We only
forward the flags that are *enabled* so that base-only games remain compatible
with engine builds that have not yet wired up every expansion (the flags simply
fall back to their Rust-side defaults).
"""

import py7wonders

EXPANSION_FLAGS = ("leaders", "cities", "armada", "edifice", "babel")


def make_env(
    players: int = 3,
    seed: int = 0,
    agents=None,
    leaders: bool = False,
    cities: bool = False,
    armada: bool = False,
    edifice: bool = False,
    babel: bool = False,
):
    """Construct a ``SevenWondersEnv`` forwarding only enabled expansion flags.

    Only expansion flags that are ``True`` are passed through to the Rust
    constructor. This keeps base-only games working even before the bindings
    accept the new keyword arguments, while expansion games work once the
    bindings are updated (in parallel).
    """
    kwargs = {"players": players, "seed": seed}
    flags = {
        "leaders": leaders,
        "cities": cities,
        "armada": armada,
        "edifice": edifice,
        "babel": babel,
    }
    for name, enabled in flags.items():
        if enabled:
            kwargs[name] = True
    if agents is not None:
        kwargs["agents"] = agents
    return py7wonders.SevenWondersEnv(**kwargs)


def expansion_label(
    leaders: bool = False,
    cities: bool = False,
    armada: bool = False,
    edifice: bool = False,
    babel: bool = False,
) -> str:
    """Return a short human-readable label for an expansion configuration."""
    parts = ["base"]
    if leaders:
        parts.append("leaders")
    if cities:
        parts.append("cities")
    if armada:
        parts.append("armada")
    if edifice:
        parts.append("edifice")
    if babel:
        parts.append("babel")
    return "+".join(parts)


def expansion_dict(
    leaders: bool = False,
    cities: bool = False,
    armada: bool = False,
    edifice: bool = False,
    babel: bool = False,
) -> dict:
    """Return a dict of the expansion flags (useful for logging)."""
    return {
        "leaders": bool(leaders),
        "cities": bool(cities),
        "armada": bool(armada),
        "edifice": bool(edifice),
        "babel": bool(babel),
    }


def use_v2_schema(
    leaders: bool = False,
    cities: bool = False,
    armada: bool = False,
    edifice: bool = False,
    babel: bool = False,
) -> bool:
    """Whether the expansion-aware v2 observation schema is needed.

    The v2 tensor (510 floats) is required whenever any expansion is enabled;
    base-only games use the v1 tensor (369 floats).
    """
    return bool(leaders or cities or armada or edifice or babel)


def observation_tensor(
    env,
    player: int,
    *,
    leaders: bool = False,
    cities: bool = False,
    armada: bool = False,
    edifice: bool = False,
    babel: bool = False,
):
    """Return the observation tensor matching the expansion configuration.

    Uses ``env.observation_tensor_v2`` (510 floats) when any expansion is
    enabled, otherwise the base ``env.observation_tensor`` (369 floats). The
    returned length always matches ``env.observation_size_current()``.
    """
    if use_v2_schema(leaders, cities, armada, edifice, babel):
        return env.observation_tensor_v2(player=player)
    return env.observation_tensor(player=player)


def observation_tensor_current(env, player: int):
    """Return the observation tensor matching the env's own schema config.

    Auto-detects v1 vs v2 from ``env.observation_size_current()`` so callers
    don't need to thread expansion flags (e.g. when there is no model to drive
    the choice). The returned length always matches
    ``env.observation_size_current()``.
    """
    if env.observation_size_current() == env.observation_size_v2():
        return env.observation_tensor_v2(player=player)
    return env.observation_tensor(player=player)


def observation_tensor_for_model(model, env, player: int):
    """Return the observation tensor matching *model*'s expected ``obs_size``.

    This is model-driven (rather than env-driven) so a single model can be
    evaluated on configurations other than the one it was trained on — most
    importantly the expansion curriculum, which uses one v2-sized (510) model
    across both base and expansion stages. A 510 model always receives the
    510-float v2 tensor (expansion features are zeroed on base-only states);
    a 369 model always receives the 369-float v1 tensor. The returned length
    therefore always matches ``model.obs_size``.
    """
    obs_size = getattr(model, "obs_size", None)
    if obs_size is not None and obs_size == env.observation_size_v2():
        return env.observation_tensor_v2(player=player)
    return env.observation_tensor(player=player)


def obs_size_for(
    leaders: bool = False,
    cities: bool = False,
    armada: bool = False,
    edifice: bool = False,
    babel: bool = False,
) -> int:
    """Query a throwaway env for the observation size of the given configuration.

    This avoids hardcoding 369/510 in ML code: the env is the source of truth
    for the schema size. ``observation_size_current`` only inspects the config,
    so it is safe to call before ``reset()``.
    """
    env = make_env(
        players=3,
        seed=0,
        leaders=leaders,
        cities=cities,
        armada=armada,
        edifice=edifice,
        babel=babel,
    )
    return env.observation_size_current()
