import jax.numpy as jnp
from HOTRG import *

# ---------------------------------------------------------------------
#  Helpers                                                            |
# ---------------------------------------------------------------------
DIR_ORDER = ("left", "up", "right", "down")   # ← axis order you already use

def _to_four_leg(t: jnp.ndarray, missing: tuple[str, ...]) -> jnp.ndarray:
    """
    Promote a boundary tensor (3‑leg or 2‑leg) to the 4‑leg bulk format
    by inserting length‑1 axes for every direction listed in *missing*.

    Example
    -------
    edge = jnp.zeros((b, b, b))          # (left, right, down) ‑‑ top edge
    edge4 = _to_four_leg(edge, ("up",))  # → shape (b, 1, b, b)
    """
    full_shape, src = [], 0
    for d in DIR_ORDER:
        if d in missing:
            full_shape.append(1)
        else:
            full_shape.append(t.shape[src])
            src += 1
    return t.reshape(full_shape)


# ---------------------------------------------------------------------
#  y‑direction boundary projectors                                    |
# ---------------------------------------------------------------------
def yProjectorEdgeBulkTop(A_edge, B_edge, C_bulk, D_bulk, chi):
    """
    Top‑row plaquette:       (edge, edge)
                             (bulk, bulk)
    `A_edge`, `B_edge` miss their **up** legs.
    """
    A4 = _to_four_leg(A_edge, ("up",))
    B4 = _to_four_leg(B_edge, ("up",))
    return yProjectorABCD(A4, B4, C_bulk, D_bulk, chi)


def yProjectorEdgeBulkBottom(A_bulk, B_bulk, C_edge, D_edge, chi):
    """
    Bottom‑row plaquette:    (bulk, bulk)
                             (edge, edge)
    `C_edge`, `D_edge` miss their **down** legs.
    """
    C4 = _to_four_leg(C_edge, ("down",))
    D4 = _to_four_leg(D_edge, ("down",))
    return yProjectorABCD(A_bulk, B_bulk, C4, D4, chi)

# ---------------------------------------------------------------------
#  x‑direction boundary projectors                                    |
# ---------------------------------------------------------------------
def xProjectorEdgeBulkLeft(A_edge, C_edge, B_bulk, D_bulk, chi):
    """
    Left‑column plaquette:   (edge, bulk)
                             (edge, bulk)
    `A_edge`, `C_edge` miss their **left** legs.
    """
    A4 = _to_four_leg(A_edge, ("left",))
    C4 = _to_four_leg(C_edge, ("left",))
    return xProjectorABCD(A4, B_bulk, C4, D_bulk, chi)


def xProjectorEdgeBulkRight(A_bulk, C_bulk, B_edge, D_edge, chi):
    """
    Right‑column plaquette:  (bulk, edge)
                             (bulk, edge)
    `B_edge`, `D_edge` miss their **right** legs.
    """
    B4 = _to_four_leg(B_edge, ("right",))
    D4 = _to_four_leg(D_edge, ("right",))
    return xProjectorABCD(A_bulk, B4, C_bulk, D4, chi)


def yProjectorCornerEdgeTopLeft(A_corner, B_edge, C_edge, D_bulk, chi):
    """
    Top‑left corner 2×2 block:
        A_corner misses **left & up**
        B_edge   misses **up**
        C_edge   misses **left**
        D_bulk   is full bulk
    """
    A4 = _to_four_leg(A_corner, ("left", "up"))
    B4 = _to_four_leg(B_edge,   ("up",))
    C4 = _to_four_leg(C_edge,   ("left",))
    return yProjectorABCD(A4, B4, C4, D_bulk, chi)

def xProjectorCornerEdgeTopLeft(A_corner, B_edge, C_edge, D_bulk, chi):
    """
    Same geometrical placement as the y‑direction variant but for an
    x‑merge.  Only the padding pattern changes.
    """
    A4 = _to_four_leg(A_corner, ("left", "up"))
    C4 = _to_four_leg(C_edge,   ("left",))
    B4 = _to_four_leg(B_edge,   ("up",))
    return xProjectorABCD(A4, B4, C4, D_bulk, chi)
# ── y‑direction merges ─────────────────────────────────────────
def yProjectorCornerEdgeTopRight(A_edge, B_corner, C_bulk, D_edge, chi):
    """
    A_edge   : misses up
    B_corner : misses up & right
    D_edge   : misses right
    """
    A4 = _to_four_leg(A_edge, ("up",))
    B4 = _to_four_leg(B_corner, ("up", "right"))
    D4 = _to_four_leg(D_edge, ("right",))
    return yProjectorABCD(A4, B4, C_bulk, D4, chi)


def yProjectorCornerEdgeBottomLeft(A_edge, B_bulk, C_corner, D_edge, chi):
    """
    C_corner : misses left & down
    A_edge   : misses left
    D_edge   : misses down
    """
    A4 = _to_four_leg(A_edge, ("left",))
    C4 = _to_four_leg(C_corner, ("left", "down"))
    D4 = _to_four_leg(D_edge, ("down",))
    return yProjectorABCD(A4, B_bulk, C4, D4, chi)


def yProjectorCornerEdgeBottomRight(A_bulk, B_edge, C_edge, D_corner, chi):
    """
    D_corner : misses right & down
    B_edge   : misses right
    C_edge   : misses down
    """
    B4 = _to_four_leg(B_edge, ("right",))
    C4 = _to_four_leg(C_edge, ("down",))
    D4 = _to_four_leg(D_corner, ("right", "down"))
    return yProjectorABCD(A_bulk, B4, C4, D4, chi)


# ── x‑direction merges ─────────────────────────────────────────
def xProjectorCornerEdgeTopRight(A_edge, B_corner, C_edge, D_bulk, chi):
    """
    B_corner : misses up & right
    A_edge   : misses up
    C_edge   : misses right
    """
    A4 = _to_four_leg(A_edge, ("up",))
    B4 = _to_four_leg(B_corner, ("up", "right"))
    C4 = _to_four_leg(C_edge, ("right",))
    return xProjectorABCD(A4, B4, C4, D_bulk, chi)


def xProjectorCornerEdgeBottomLeft(A_corner, B_edge, C_edge, D_bulk, chi):
    """
    A_corner : misses left & down
    B_edge   : misses down
    C_edge   : misses left
    """
    A4 = _to_four_leg(A_corner, ("left", "down"))
    B4 = _to_four_leg(B_edge,   ("down",))
    C4 = _to_four_leg(C_edge,   ("left",))
    return xProjectorABCD(A4, B4, C4, D_bulk, chi)


def xProjectorCornerEdgeBottomRight(A_bulk, B_edge, C_edge, D_corner, chi):
    """
    D_corner : misses right & down
    B_edge   : misses down
    C_edge   : misses right
    """
    B4 = _to_four_leg(B_edge, ("down",))
    C4 = _to_four_leg(C_edge, ("right",))
    D4 = _to_four_leg(D_corner, ("right", "down"))
    return xProjectorABCD(A_bulk, B4, C4, D4, chi)