from util import *
import math
import numpy as np
@jax.jit
def rescale_tensor(t):
    """Rescales tensor by max absolute value and returns log scaling factor."""
    max_abs_val = jnp.max(jnp.abs(t))
    # Prevent division by zero and log(0)
    safe_max_abs_val = jnp.maximum(max_abs_val, 1e-30)
    t_rescaled = t / safe_max_abs_val
    log_scale = jnp.log(safe_max_abs_val)
    return t_rescaled, log_scale

# --------------------------------------------------------------------
EPS = 1.0e-4                     # ← 1 × 10⁻⁴  (feel free to tweak)
# constants ----------------------------------------------------------
EPS = 1.0e-4              # ← your “1 × 10⁻⁴”

def compute_critical_curve(n_p1=600, target_entropy_base3=0.5, base=3.0):
    """Return arrays (p1c, p2c) for the critical line defined by
       -sum_k p_k log_base(p_k) = target_entropy_base3, with p0=1-p1-p2.
       We solve for p2 at each p1 by bisection.
    """
    def S3(p0, p1, p2):
        ps = np.array([p0, p1, p2], dtype=float)
        mask = ps > 0
        vals = np.zeros_like(ps)
        vals[mask] = -ps[mask] * (np.log(ps[mask]) / np.log(base))
        return np.sum(vals)

    def f_entropy(p1, p2):
        p0 = 1.0 - p1 - p2
        if p0 < 0 or p1 < 0 or p2 < 0:
            return np.nan
        return S3(p0, p1, p2) - target_entropy_base3

    p1_vals = np.linspace(0.0, 1.0/3.0, n_p1)
    cp1, cp2 = [], []
    for p1 in p1_vals:
        lo = p1
        hi = 2.0/3.0 - p1
        if hi < lo:
            continue
        flo = f_entropy(p1, lo)
        fhi = f_entropy(p1, hi)
        # bracket if needed
        if np.isnan(flo) or np.isnan(fhi) or flo * fhi > 0:
            grid = np.linspace(lo, hi, 100)
            found = False
            prev = f_entropy(p1, grid[0])
            for a, b in zip(grid[:-1], grid[1:]):
                fa = prev
                fb = f_entropy(p1, b)
                if not (np.isnan(fa) or np.isnan(fb)) and fa * fb <= 0:
                    lo, hi = a, b
                    flo, fhi = fa, fb
                    found = True
                    break
                prev = fb
            if not found:
                continue
        # bisection
        for _ in range(70):
            mid = 0.5*(lo+hi)
            fm = f_entropy(p1, mid)
            if np.isnan(fm):
                break
            if flo * fm <= 0:
                hi, fhi = mid, fm
            else:
                lo, flo = mid, fm
        cp1.append(p1)
        cp2.append(0.5*(lo+hi))
    return np.array(cp1), np.array(cp2)

def distances_to_polyline(px, py, x_line, y_line, batch=5000):
    """Euclidean distances from points (px,py) to a polyline defined by (x_line,y_line).
       Vectorized over segments; processes in batches to limit memory.
    """
    px = np.asarray(px)
    py = np.asarray(py)
    n = px.size
    seg_x1 = x_line[:-1]
    seg_y1 = y_line[:-1]
    dx = x_line[1:] - x_line[:-1]
    dy = y_line[1:] - y_line[:-1]
    seg_len2 = dx*dx + dy*dy

    dmin = np.empty(n, dtype=float)
    for start in range(0, n, batch):
        end = min(start+batch, n)
        X = px[start:end][:, None]
        Y = py[start:end][:, None]
        # project onto each segment
        t = ((X - seg_x1) * dx + (Y - seg_y1) * dy) / seg_len2
        t = np.clip(t, 0.0, 1.0)
        qx = seg_x1 + t*dx
        qy = seg_y1 + t*dy
        dist2 = (X - qx)**2 + (Y - qy)**2
        dmin[start:end] = np.sqrt(dist2.min(axis=1))
    return dmin

def triangular_grid(step):
    """Generate (p1,p2) within triangle: 0<=p1<=1/3, p1<=p2, p1+p2<=2/3, spaced by 'step'."""
    pts = []
    p1_vals = np.arange(0.0, 1.0/3.0 + 1e-12, step)
    for p1 in p1_vals:
        p2_min = p1
        p2_max = 2.0/3.0 - p1
        if p2_max < p2_min - 1e-12:
            continue
        p2_vals = np.arange(p2_min, p2_max + 1e-12, step)
        for p2 in p2_vals:
            pts.append((p1, p2))
    return np.array(pts)

crit_p1, crit_p2 = compute_critical_curve(n_p1=700)

# -----------------------------
# Build adaptive grids by Euclidean distance to the critical line
# -----------------------------
fine_step, med_step, coarse_step = 0.01, 0.02, 0.08

grid_fine = triangular_grid(fine_step)
grid_med  = triangular_grid(med_step)
grid_coarse = triangular_grid(coarse_step)

d_fine = distances_to_polyline(grid_fine[:,0], grid_fine[:,1], crit_p1, crit_p2)
d_med  = distances_to_polyline(grid_med[:,0],  grid_med[:,1],  crit_p1, crit_p2)
d_coarse = distances_to_polyline(grid_coarse[:,0], grid_coarse[:,1], crit_p1, crit_p2)

sel_fine = d_fine <= 0.03
sel_med  = (d_med > 0.03) & (d_med <= 0.1)
sel_coarse = d_coarse > 0.1

pts_fine = grid_fine[sel_fine]
pts_med  = grid_med[sel_med]
pts_coarse = grid_coarse[sel_coarse]