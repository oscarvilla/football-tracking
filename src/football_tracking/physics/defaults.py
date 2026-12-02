"""Default player kinematics, one value for every player.

The original project bounded each parameter to a plausible range for
professional footballers. When there is no per-player estimate, it used the
midpoint of the range, and so do we:

    parameter   range           default   meaning
    v_max       6.5 - 10.2 m/s  8.35      top running speed (30 km/h)
    a_max       3.0 - 6.5 m/s2  4.75      acceleration up to v_max
    tau_react   0.25 - 0.80 s   0.525     time before reacting; until then
                                          the player keeps their velocity

These are the same for everyone, so space control here reflects positions and
current velocities, not who is fast. Per-player values (for example v_max
from metrics.peak_speed) are a possible later refinement.
"""

V_MAX_RANGE = (6.5, 10.2)
A_MAX_RANGE = (3.0, 6.5)
TAU_REACT_RANGE = (0.25, 0.80)

DEFAULT_V_MAX = sum(V_MAX_RANGE) / 2
DEFAULT_A_MAX = sum(A_MAX_RANGE) / 2
DEFAULT_TAU_REACT = sum(TAU_REACT_RANGE) / 2
