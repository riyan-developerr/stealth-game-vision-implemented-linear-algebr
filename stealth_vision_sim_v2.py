"""
Stealth Game Enemy Vision & Cover Simulator v2 (ES205 Linear Algebra)
=====================================================================
Interactive, projector-friendly 2D stealth-detection simulator built with
NumPy and Matplotlib. Demonstrates three Linear Algebra concepts in sequence:
  - Module 1 (Student 1): 2D Orthogonal Rotation Matrix (Indigo)
  - Module 2 (Student 2): Dot Product & Unit Vectors / Vision Cone (Orange)
  - Module 3 (Student 3): Orthogonal Projection & Cover (Purple)

Features:
  - Full [-8, 8] x [-8, 8] map with Guard centered at (0, 0)
  - Overlap protection (pillars never cover the Guard or Player)
  - 4 Concept View buttons ("1 Rotation", "2 Vision Cone", "3 Cover", "Show All")
  - Direct mouse dragging for Player, Pillars, and Guard arrow tip (f)
  - Smooth Play/Pause patrol sweep (+/-60 deg with angle wrapping, no full redraws)
  - 1 to 3 movable cover pillars with per-pillar blocking identification
  - Live computed R^T R matrix display and >= 11 pt projector typography

Dependencies: numpy, matplotlib
Run with:     python stealth_vision_sim_v2.py
"""

import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Wedge
from matplotlib.widgets import Button, Slider


# =============================================================================
# GLOBAL CONSTANTS, CONSISTENT CONCEPT COLOURS & PRESETS
# =============================================================================

GUARD_POS = np.array([0.0, 0.0])  # Guard is fixed at the origin (0, 0)
MAP_MIN = -8.0                    # Room lower coordinate bound
MAP_MAX = 8.0                     # Room upper coordinate bound
VISION_RANGE = 7.0                # Maximum guard sight distance
FOV_DEG = 90.0                    # Total field of view (degrees)
HALF_FOV_DEG = FOV_DEG / 2.0      # 45 deg -> cos(45 deg) ~= 0.7071
EPS = 1e-9                        # Small tolerance for floating-point boundaries
OVERLAP_CLEARANCE = 0.15          # Minimum gap between pillar edge and Guard/Player
MAX_PILLARS = 3                   # Maximum number of simultaneous pillars
MIN_RADIUS = 0.3
MAX_RADIUS = 2.5

# One consistent colour per Linear Algebra concept across buttons, map, and panel
COLOR_ROT = "#1D4ED8"             # Module 1: Rotation (Indigo)
COLOR_ROT_BG = "#DBEAFE"
COLOR_CONE = "#C2410C"            # Module 2: Vision Cone (Burnt Orange)
COLOR_CONE_BG = "#FFEDD5"
COLOR_CONE_FILL = "#FED7AA"
COLOR_COVER = "#7E22CE"           # Module 3: Cover / Projection (Purple)
COLOR_COVER_BG = "#F3E8FF"
COLOR_ALL = "#334155"             # Show All (Slate)
COLOR_ALL_BG = "#E2E8F0"

# Semantic verdict colours (status banner & blocking emphasis)
COLOR_HIDDEN = "#15803D"          # Green
COLOR_HIDDEN_BG = "#DCFCE7"
COLOR_SPOTTED = "#B91C1C"         # Red
COLOR_SPOTTED_BG = "#FEE2E2"
COLOR_SPOTTED_CONE = "#FCA5A5"
COLOR_SAFE = "#334155"            # Slate gray-blue
COLOR_SAFE_BG = "#F1F5F9"
COLOR_OUT_CONE = "#0369A1"        # Calm blue
COLOR_OUT_CONE_BG = "#E0F2FE"

PRESETS = {
    "preset1": {
        "name": "Preset 1: Hidden",
        "angle_deg": 0.0,
        "player_pos": np.array([4.0, 3.0]),
        "pillar_pos": np.array([1.0, 2.0]),
        "pillar_radius": 1.2,
    },
    "preset2": {
        "name": "Preset 2: Spotted",
        "angle_deg": 0.0,
        "player_pos": np.array([5.0, 0.0]),
        "pillar_pos": np.array([1.0, 2.0]),
        "pillar_radius": 1.2,
    },
    "preset3": {
        "name": "Preset 3: Outside Cone",
        "angle_deg": 90.0,
        "player_pos": np.array([5.0, 0.0]),
        "pillar_pos": np.array([1.0, 2.0]),
        "pillar_radius": 1.2,
    },
}

CONCEPT_EXPLANATIONS = {
    "rotation": (
        "A 2x2 orthogonal rotation matrix turns the guard's unit\n"
        "facing vector f_0 without stretching or distorting it."
    ),
    "cone": (
        "The dot product of two unit vectors equals cos(angle),\n"
        "letting us test the 90° vision cone quickly."
    ),
    "cover": (
        "Orthogonal projection splits pillar vector w into a part\n"
        "along the sight line (proj_w) and shortest offset z."
    ),
    "all": (
        "All three modules run in order: Rotate Guard -> Test\n"
        "Vision Cone -> Project Pillar(s) for Cover."
    ),
}


# =============================================================================
# DISPLAY & GEOMETRY HELPERS
# =============================================================================

def clean_zero(value):
    """Avoid displaying '-0.00' caused by tiny floating-point rounding errors."""
    return 0.0 if abs(value) < EPS else float(value)


def format_vec(vec, decimals=2):
    """Format a 2D vector cleanly as [x, y]."""
    x = clean_zero(vec[0])
    y = clean_zero(vec[1])
    return f"[{x: .{decimals}f}, {y: .{decimals}f}]"


def wrap_angle_deg(angle_deg):
    """Wrap any angle cleanly into [0, 360), e.g., 0 - 60 -> 300."""
    wrapped = float(angle_deg) % 360.0
    return 0.0 if abs(wrapped) < 1e-9 or abs(wrapped - 360.0) < 1e-9 else wrapped


def clamp_label_pos(x, y, xmin=-7.0, xmax=7.0, ymin=-7.3, ymax=7.3):
    """Keep text annotations neatly inside the [-8, 8] map bounds."""
    return (min(max(float(x), xmin), xmax), min(max(float(y), ymin), ymax))


def pillar_overlaps_actor(pillar_pos, pillar_radius, guard_pos, player_pos):
    """
    Check if a circular pillar would cover the Guard or the Player.
    Returns (True, reason_str) if invalid, else (False, '').
    """
    if float(np.linalg.norm(pillar_pos - guard_pos)) <= pillar_radius + OVERLAP_CLEARANCE:
        return True, "Guard"
    if float(np.linalg.norm(pillar_pos - player_pos)) <= pillar_radius + OVERLAP_CLEARANCE:
        return True, "Player"
    return False, ""


def player_inside_any_pillar(player_pos, pillars):
    """Return 1-based pillar index if player_pos is covered by any pillar, else None."""
    for idx, pillar in enumerate(pillars):
        dist = float(np.linalg.norm(player_pos - pillar["pos"]))
        if dist <= pillar["radius"] + OVERLAP_CLEARANCE:
            return idx + 1
    return None


def find_safe_new_pillar_pos(guard_pos, player_pos, pillars, new_radius=1.0):
    """
    Find a clean position inside [-6.5, 6.5]^2 where a new pillar does not
    cover the Guard, the Player, or any existing pillar.
    """
    preferred = [
        (-3.0, 2.0),
        (2.0, -3.0),
        (-3.0, -3.0),
        (3.5, 4.5),
        (-4.0, 4.0),
        (4.5, -3.5),
        (-5.0, 0.0),
        (0.0, 5.0),
        (0.0, -5.0),
    ]
    grid_candidates = [
        (float(gx), float(gy))
        for gx in np.arange(-6.0, 6.5, 1.5)
        for gy in np.arange(-6.0, 6.5, 1.5)
    ]

    for cx, cy in preferred + grid_candidates:
        cand = np.array([cx, cy], dtype=float)
        overlaps, _ = pillar_overlaps_actor(cand, new_radius, guard_pos, player_pos)
        if overlaps:
            continue
        # Ensure the new pillar also does not overlap any existing pillar
        hits_pillar = any(
            float(np.linalg.norm(cand - p["pos"])) <= (new_radius + p["radius"] + OVERLAP_CLEARANCE)
            for p in pillars
        )
        if not hits_pillar:
            return cand
    return None


# =============================================================================
# STUDENT 1 — MODULE 1: 2D ORTHOGONAL ROTATION MATRIX (FORMULAS UNTOUCHED)
# =============================================================================

def module1_rotate_guard(angle_deg):
    """
    Aim the guard by rotating the base East unit vector f_0 = [1, 0]
    counterclockwise by angle_deg using a 2x2 orthogonal rotation matrix R.

    Formula:
        R = [[cos(theta), -sin(theta)],
             [sin(theta),  cos(theta)]]
        f = R @ f_0

    Orthogonality properties:
        R^T @ R = I   and   ||f|| = 1  (pure rotation, no stretching)
    """
    # Step 1.1: Start with base unit vector pointing East (+x axis)
    f_0 = np.array([1.0, 0.0])

    # Step 1.2: Convert angle from degrees to radians
    theta = np.radians(angle_deg)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    # Step 1.3: Construct the 2x2 counterclockwise orthogonal rotation matrix R
    R = np.array([
        [cos_t, -sin_t],
        [sin_t,  cos_t],
    ])

    # Step 1.4: Multiply R by f_0 to get the guard's unit facing vector f
    f = R @ f_0

    # Step 1.5: Verify orthogonality (R^T @ R == I) and unit length (||f|| == 1)
    R_T_R = R.T @ R
    f_norm = float(np.linalg.norm(f))
    ortho_error = float(np.linalg.norm(R_T_R - np.eye(2)))

    return {
        "angle_deg": float(angle_deg),
        "theta_rad": float(theta),
        "f_0": f_0,
        "R": R,
        "f": f,
        "R_T_R": R_T_R,
        "f_norm": f_norm,
        "ortho_error": ortho_error,
    }


# =============================================================================
# STUDENT 2 — MODULE 2: DOT PRODUCT & UNIT VECTORS (FORMULAS UNTOUCHED)
# =============================================================================

def module2_check_vision_cone(
    guard_pos, facing_vec, player_pos, vision_range=VISION_RANGE, half_fov_deg=HALF_FOV_DEG
):
    """
    Check whether the player lies within the guard's vision range and
    90-degree vision cone (+/- 45 deg from facing vector f).

    Formulas:
        d       = player_pos - guard_pos
        dist    = ||d||
        d_hat   = d / ||d||
        dot_val = f . d_hat = cos(angle between f and d)

    Player is potentially visible iff:
        dist <= vision_range   AND   dot_val >= cos(half_fov_deg)
    """
    # Step 2.1: Compute vector from guard to player and Euclidean distance
    d = player_pos - guard_pos
    dist = float(np.linalg.norm(d))
    cos_threshold = float(np.cos(np.radians(half_fov_deg)))

    # Step 2.2: Safely handle zero distance (player standing on top of guard)
    if dist < EPS:
        d_hat = np.array([0.0, 0.0])
        dot_val = 1.0
        angle_between_deg = 0.0
        in_range = True
        in_cone = True
    else:
        # Step 2.3: Normalize d into unit direction vector d_hat
        d_hat = d / dist

        # Step 2.4: Compute cosine similarity via dot product f . d_hat
        dot_val = float(np.dot(facing_vec, d_hat))
        angle_between_deg = float(np.degrees(np.arccos(np.clip(dot_val, -1.0, 1.0))))

        # Step 2.5: Evaluate range and cone thresholds
        in_range = dist <= (vision_range + EPS)
        in_cone = dot_val >= (cos_threshold - EPS)

    in_vision = in_range and in_cone

    return {
        "d": d,
        "dist": dist,
        "d_hat": d_hat,
        "dot_val": dot_val,
        "cos_threshold": cos_threshold,
        "angle_between_deg": angle_between_deg,
        "vision_range": float(vision_range),
        "half_fov_deg": float(half_fov_deg),
        "in_range": in_range,
        "in_cone": in_cone,
        "in_vision": in_vision,
    }


# =============================================================================
# STUDENT 3 — MODULE 3: ORTHOGONAL PROJECTION & COVER (FORMULAS UNTOUCHED)
# =============================================================================

def module3_check_pillar_cover(guard_pos, player_pos, pillar_pos, pillar_radius):
    """
    Determine if the circular pillar blocks the line of sight from guard to
    player by decomposing the guard-to-pillar vector w into components
    parallel and orthogonal to the line-of-sight vector d.

    Formulas:
        d        = player_pos - guard_pos
        w        = pillar_pos - guard_pos
        t        = (w . d) / (d . d)         (scalar projection along d)
        proj_w   = t * d                     (component parallel to d)
        z        = w - proj_w                (component orthogonal to d)
        perp_dist = ||z||                    (shortest distance to sight line)

    Blocking Rule:
        Pillar blocks vision ONLY IF (0 < t < 1) AND (||z|| <= pillar_radius).
    """
    # Step 3.1: Compute line-of-sight vector d and guard-to-pillar vector w
    d = player_pos - guard_pos
    w = pillar_pos - guard_pos
    d_dot_d = float(np.dot(d, d))

    # Step 3.2: Handle zero-length sight vector safely
    if d_dot_d < EPS:
        t = 0.0
        proj_w = np.array([0.0, 0.0])
        z = w.copy()
        perp_dist = float(np.linalg.norm(z))
        between_guard_and_player = False
        within_radius = perp_dist <= (pillar_radius + EPS)
        is_blocked = False
        ortho_dot = 0.0
    else:
        # Step 3.3: Compute scalar projection factor t = (w . d) / (d . d)
        w_dot_d = float(np.dot(w, d))
        t = w_dot_d / d_dot_d

        # Step 3.4: Vector decomposition  w = proj_w + z  (with proj_w perp z)
        proj_w = t * d
        z = w - proj_w

        # Step 3.5: Shortest perpendicular distance from pillar center to sight line
        perp_dist = float(np.linalg.norm(z))
        ortho_dot = float(np.dot(proj_w, z))  # Always ~0 (orthogonality check)

        # Step 3.6: Check strict betweenness (0 < t < 1) and radius collision
        between_guard_and_player = (0.0 < t < 1.0)
        within_radius = perp_dist <= (pillar_radius + EPS)
        is_blocked = between_guard_and_player and within_radius

    # Describe t position clearly for the live math panel
    if d_dot_d < EPS:
        t_location = "N/A (dist = 0)"
    elif t <= 0.0:
        t_location = "Behind Guard (t <= 0)"
    elif t >= 1.0:
        t_location = "Behind Player (t >= 1)"
    else:
        t_location = "Between Guard & Player"

    return {
        "w": w,
        "t": t,
        "proj_w": proj_w,
        "proj_point": guard_pos + proj_w,
        "z": z,
        "perp_dist": perp_dist,
        "pillar_radius": float(pillar_radius),
        "ortho_dot": ortho_dot,
        "between_guard_and_player": between_guard_and_player,
        "within_radius": within_radius,
        "is_blocked": is_blocked,
        "t_location": t_location,
    }


# =============================================================================
# MULTI-PILLAR DETECTION PIPELINE & CHECKLIST FORMATTING
# =============================================================================

def run_detection_pipeline(angle_deg, player_pos, pillars):
    """
    Execute Modules 1, 2, and 3 (across 1..3 pillars) and determine the verdict.
    Player is hidden if ANY pillar blocks line of sight.
    """
    m1 = module1_rotate_guard(angle_deg)
    m2 = module2_check_vision_cone(
        GUARD_POS, m1["f"], player_pos, VISION_RANGE, HALF_FOV_DEG
    )
    m3_list = [
        module3_check_pillar_cover(GUARD_POS, player_pos, p["pos"], p["radius"])
        for p in pillars
    ]
    blocking_indices = [i for i, res in enumerate(m3_list) if res["is_blocked"]]
    any_blocked = len(blocking_indices) > 0
    blocking_names = ", ".join(f"P{i + 1}" for i in blocking_indices)

    if not m2["in_range"]:
        verdict = "SAFE (Out of Range)"
        short_verdict = "SAFE (OUT OF RANGE)"
        color = COLOR_SAFE
        banner_bg = COLOR_SAFE_BG
        cone_fill = COLOR_CONE_FILL
    elif not m2["in_cone"]:
        verdict = "SAFE (Outside Vision Cone)"
        short_verdict = "SAFE (OUTSIDE CONE)"
        color = COLOR_OUT_CONE
        banner_bg = COLOR_OUT_CONE_BG
        cone_fill = COLOR_CONE_FILL
    elif any_blocked:
        verdict = f"HIDDEN (Blocked by {blocking_names})"
        short_verdict = "HIDDEN"
        color = COLOR_HIDDEN
        banner_bg = COLOR_HIDDEN_BG
        cone_fill = COLOR_CONE_FILL
    else:
        verdict = "SPOTTED!"
        short_verdict = "SPOTTED!"
        color = COLOR_SPOTTED
        banner_bg = COLOR_SPOTTED_BG
        cone_fill = COLOR_SPOTTED_CONE

    range_yes_no = "YES" if m2["in_range"] else "NO"
    cone_yes_no = "YES" if m2["in_cone"] else "NO"
    blocked_text = f"YES ({blocking_names})" if any_blocked else "NO"
    checklist_text = (
        f"In range: {range_yes_no}   |   "
        f"In cone: {cone_yes_no}   |   "
        f"Blocked: {blocked_text}   ->   {short_verdict}"
    )

    return {
        "m1": m1,
        "m2": m2,
        "m3_list": m3_list,
        "blocking_indices": blocking_indices,
        "blocking_names": blocking_names,
        "any_blocked": any_blocked,
        "verdict": verdict,
        "short_verdict": short_verdict,
        "checklist_text": checklist_text,
        "color": color,
        "banner_bg": banner_bg,
        "cone_fill": cone_fill,
    }


def build_panel_content(results, view_mode, selected_idx):
    """
    Build the title, accent colour, 1-sentence explanation, and math text
    for the active view mode ('rotation', 'cone', 'cover', or 'all').
    """
    m1 = results["m1"]
    m2 = results["m2"]
    m3 = results["m3_list"][selected_idx]
    sel_name = f"P{selected_idx + 1}"

    R = m1["R"]
    r00, r01 = clean_zero(R[0, 0]), clean_zero(R[0, 1])
    r10, r11 = clean_zero(R[1, 0]), clean_zero(R[1, 1])

    RTR = m1["R_T_R"]
    g00, g01 = clean_zero(RTR[0, 0]), clean_zero(RTR[0, 1])
    g10, g11 = clean_zero(RTR[1, 0]), clean_zero(RTR[1, 1])

    range_cmp = "<=" if m2["in_range"] else ">"
    range_flag = "IN RANGE" if m2["in_range"] else "OUT OF RANGE"
    cone_cmp = ">=" if m2["in_cone"] else "<"
    cone_flag = "IN CONE" if m2["in_cone"] else "OUTSIDE CONE"

    dist_cmp = "<=" if m3["within_radius"] else ">"
    sel_block_flag = "BLOCKS SIGHT" if m3["is_blocked"] else "CLEAR"

    if results["any_blocked"]:
        if m3["is_blocked"]:
            overall_cover = f"BLOCKED by {results['blocking_names']}"
        else:
            overall_cover = (
                f"BLOCKED by {results['blocking_names']}  ({sel_name} is clear)"
            )
    else:
        overall_cover = "NOT BLOCKED (all pillars clear)"

    if view_mode == "rotation":
        title = "1. Rotation Matrix  (Student 1)"
        accent = COLOR_ROT
        body = "\n".join([
            f"Angle:  theta = {m1['angle_deg']:5.1f}°  ({m1['theta_rad']:.3f} rad)",
            "Base:   f_0   = [ 1.00,  0.00]",
            "",
            f"R     = [ {r00:6.3f}  {r01:6.3f} ]",
            f"        [ {r10:6.3f}  {r11:6.3f} ]",
            "",
            f"f     = R @ f_0 = {format_vec(m1['f'], 3)}",
            f"||f|| = {m1['f_norm']:.3f}  (pure rotation, no stretch)",
            "",
            f"R^T R = [ {g00:6.3f}  {g01:6.3f} ]  (computed)",
            f"        [ {g10:6.3f}  {g11:6.3f} ]  err = {m1['ortho_error']:.1e}",
        ])
    elif view_mode == "cone":
        title = "2. Vision Cone & Dot Product  (Student 2)"
        accent = COLOR_CONE
        body = "\n".join([
            f"Guard -> Player:  d = {format_vec(m2['d'])}",
            f"Distance:     ||d|| = {m2['dist']:5.2f} {range_cmp} {m2['vision_range']:.1f}",
            f"Range check:          -> {range_flag}",
            "",
            f"Unit vector:  d_hat = d / ||d||",
            f"                    = {format_vec(m2['d_hat'], 3)}",
            f"Guard aim:    f     = {format_vec(m1['f'], 3)}",
            "",
            f"Dot product:  f · d_hat = {m2['dot_val']:6.3f}",
            f"Threshold:    cos(45°)  = {m2['cos_threshold']:6.3f}",
            f"Cone check:   {m2['dot_val']:6.3f} {cone_cmp} 0.707  -> {cone_flag}",
            f"Angle(f, d):  {m2['angle_between_deg']:5.1f}°  (half-FOV = 45°)",
        ])
    elif view_mode == "cover":
        title = f"3. Orthogonal Projection & Cover — {sel_name}  (Student 3)"
        accent = COLOR_COVER
        body = "\n".join([
            f"Inspecting:  {sel_name}  (radius r = {m3['pillar_radius']:.1f})",
            f"w      = pillar - guard  = {format_vec(m3['w'])}",
            f"t      = (w · d)/(d · d) = {m3['t']:6.3f}",
            f"         -> {m3['t_location']}",
            f"proj_w = t * d           = {format_vec(m3['proj_w'])}",
            f"z      = w - proj_w      = {format_vec(m3['z'])}",
            f"Check:   proj_w · z      = {clean_zero(m3['ortho_dot']):.2f}  (z perp d)",
            f"||z||  = {m3['perp_dist']:5.2f} {dist_cmp} {m3['pillar_radius']:.2f} (r)  -> {sel_block_flag}",
            "",
            f"All Pillars ({len(results['m3_list'])}): {overall_cover}",
        ])
    else:
        title = "All Modules Summary"
        accent = COLOR_ALL
        body = "\n".join([
            f"[1] ROTATION  theta = {m1['angle_deg']:5.1f}°,  f = {format_vec(m1['f'], 2)}",
            f"    R = [{r00:5.2f} {r01:5.2f}]   R^T R = [{g00:5.2f} {g01:5.2f}]",
            f"        [{r10:5.2f} {r11:5.2f}]           [{g10:5.2f} {g11:5.2f}]",
            "",
            f"[2] CONE  d = {format_vec(m2['d'])}, ||d|| = {m2['dist']:.2f} ({range_flag})",
            f"    d_hat = {format_vec(m2['d_hat'], 2)}, f·d_hat = {m2['dot_val']:.3f} ({cone_flag})",
            "",
            f"[3] COVER ({sel_name}, r = {m3['pillar_radius']:.1f})  t = {m3['t']:.3f}",
            f"    proj_w = {format_vec(m3['proj_w'])},  z = {format_vec(m3['z'])}",
            f"    ||z|| = {m3['perp_dist']:.2f} {dist_cmp} {m3['pillar_radius']:.2f} -> {sel_block_flag}",
            f"    Overall: {overall_cover}",
        ])

    return title, accent, CONCEPT_EXPLANATIONS[view_mode], body


# =============================================================================
# INTERACTIVE SIMULATOR (PERSISTENT ARTISTS — NO FULL CLEAR PER FRAME)
# =============================================================================

def create_simulator():
    """Create the interactive simulator with persistent updatable artists."""
    fig = plt.figure(figsize=(13.6, 7.2), facecolor="white")
    if fig.canvas.manager is not None:
        fig.canvas.manager.set_window_title(
            "ES205 Linear Algebra — Stealth Game Vision & Cover Simulator (v2)"
        )

    # -------------------------------------------------------------------------
    # APPLICATION STATE
    # -------------------------------------------------------------------------
    init = PRESETS["preset1"]
    state = {
        "angle_deg": float(init["angle_deg"]),
        "player_pos": init["player_pos"].copy(),
        "pillars": [
            {"pos": init["pillar_pos"].copy(), "radius": float(init["pillar_radius"])}
        ],
        "selected_pillar": 0,
        "view_mode": "all",                 # 'rotation', 'cone', 'cover', 'all'
        "drag_target": None,                # None, 'player', 'aim', or ('pillar', idx)
        "patrol_active": False,
        "patrol_center": 0.0,
        "patrol_start_time": 0.0,
        "patrol_tick_count": 0,
        "patrol_updating_slider": False,    # Guard so patrol never auto-pauses itself
        "syncing_sliders": False,           # Guard for batch preset / selection sync
        "bg_map": None,                     # Cached static background for fast blitting
        "last_verdict": None,
        "notice_msg": "Drag Player, Pillar, or the tip of arrow f directly on the map.",
        "notice_is_warning": False,
        "last_results": None,
    }

    # -------------------------------------------------------------------------
    # 1. TOP STATUS BANNER & VERDICT CHECKLIST
    # -------------------------------------------------------------------------
    ax_banner = fig.add_axes([0.02, 0.922, 0.96, 0.062])
    ax_banner.set_xticks([])
    ax_banner.set_yticks([])
    for spine in ax_banner.spines.values():
        spine.set_linewidth(2.0)
    banner_text = ax_banner.text(
        0.5, 0.5, "", ha="center", va="center",
        fontsize=15, fontweight="bold", transform=ax_banner.transAxes,
    )

    ax_check = fig.add_axes([0.02, 0.866, 0.96, 0.046])
    ax_check.set_xticks([])
    ax_check.set_yticks([])
    ax_check.set_facecolor("#F8FAFC")
    for spine in ax_check.spines.values():
        spine.set_edgecolor("#CBD5E1")
        spine.set_linewidth(1.2)
    checklist_text = ax_check.text(
        0.5, 0.5, "", ha="center", va="center",
        fontsize=11.5, fontweight="bold", color="#0F172A",
        transform=ax_check.transAxes,
    )

    # -------------------------------------------------------------------------
    # 2. LEFT PANEL: EXPANDED [-8, 8] INTERACTIVE MAP (PERSISTENT ARTISTS)
    # -------------------------------------------------------------------------
    ax_map = fig.add_axes([0.045, 0.220, 0.420, 0.610])
    ax_map.set_xlim(MAP_MIN, MAP_MAX)
    ax_map.set_ylim(MAP_MIN, MAP_MAX)
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_xticks(np.arange(-8, 9, 2))
    ax_map.set_yticks(np.arange(-8, 9, 2))
    ax_map.tick_params(labelsize=11, colors="#1E293B")
    ax_map.grid(True, linestyle="--", linewidth=0.65, color="#CBD5E1", alpha=0.85, zorder=0)
    ax_map.axhline(0.0, color="#94A3B8", linewidth=1.0, zorder=1)
    ax_map.axvline(0.0, color="#94A3B8", linewidth=1.0, zorder=1)
    ax_map.set_xlabel("X", fontsize=11, fontweight="bold", color="#1E293B", labelpad=3)
    ax_map.set_ylabel("Y", fontsize=11, fontweight="bold", color="#1E293B", labelpad=3)
    ax_map.set_title(
        "2D Stealth Room  (Guard at Origin)",
        fontsize=12, fontweight="bold", color="#0F172A", pad=7,
    )

    # -- Module 2 Persistent Artists (Vision Cone & Sight Line) --
    range_circle = Circle(
        (0.0, 0.0), radius=VISION_RANGE, fill=False,
        edgecolor=COLOR_CONE, linestyle=":", linewidth=1.3, alpha=0.45, zorder=1,
    )
    ax_map.add_patch(range_circle)

    cone_wedge = Wedge(
        center=(0.0, 0.0), r=VISION_RANGE, theta1=-45.0, theta2=45.0,
        facecolor=COLOR_CONE_FILL, edgecolor=COLOR_CONE,
        alpha=0.34, linewidth=1.6, zorder=2,
    )
    ax_map.add_patch(cone_wedge)

    (los_line,) = ax_map.plot(
        [0.0, 4.0], [0.0, 3.0], linestyle="--", linewidth=2.2,
        color=COLOR_CONE, zorder=4,
    )
    d_hat_arrow = FancyArrowPatch(
        (0.0, 0.0), (0.8, 0.6),
        arrowstyle="-|>,head_length=7,head_width=4.5",
        color=COLOR_CONE, linewidth=2.4, zorder=8,
    )
    ax_map.add_patch(d_hat_arrow)
    d_label = ax_map.text(
        2.0, 1.5, "d", fontsize=11, fontweight="bold", style="italic",
        color=COLOR_CONE, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85),
        zorder=9,
    )
    d_hat_label = ax_map.text(
        1.0, 0.8, "d_hat", fontsize=11, fontweight="bold",
        color=COLOR_CONE, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85),
        zorder=9,
    )

    # -- Module 1 Persistent Artists (Rotation Matrix: f_0, arc theta, f) --
    (f0_line,) = ax_map.plot(
        [0.0, 2.2], [0.0, 0.0], linestyle=":", linewidth=1.8,
        color=COLOR_ROT, alpha=0.6, zorder=5,
    )
    f0_label = ax_map.text(
        2.5, -0.55, "f_0", fontsize=11, fontweight="bold", color=COLOR_ROT,
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.85),
        zorder=9,
    )
    (theta_arc_line,) = ax_map.plot(
        [], [], linestyle="-", linewidth=1.8, color=COLOR_ROT, zorder=5
    )
    theta_label = ax_map.text(
        1.4, 0.5, "θ", fontsize=11.5, fontweight="bold", color=COLOR_ROT,
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
        zorder=9,
    )
    (aim_guide_line,) = ax_map.plot(
        [0.0, 7.0], [0.0, 0.0], linestyle=":", linewidth=1.1,
        color=COLOR_ROT, alpha=0.35, zorder=3,
    )
    f_arrow = FancyArrowPatch(
        (0.0, 0.0), (1.0, 0.0),
        arrowstyle="-|>,head_length=8,head_width=5",
        color=COLOR_ROT, linewidth=3.0, zorder=9,
    )
    ax_map.add_patch(f_arrow)
    (f_tip_handle,) = ax_map.plot(
        [1.0], [0.0], marker="o", markersize=8.5,
        markerfacecolor="white", markeredgecolor=COLOR_ROT,
        markeredgewidth=2.0, linestyle="None", zorder=10,
    )
    f_label = ax_map.text(
        1.3, -0.65, "f", fontsize=11.5, fontweight="bold", style="italic",
        color=COLOR_ROT, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
        zorder=10,
    )

    # -- Guard & Player Markers --
    (guard_marker,) = ax_map.plot(
        [0.0], [0.0], marker="o", markersize=11,
        color=COLOR_ROT, markeredgecolor="white", markeredgewidth=1.6, zorder=10,
    )
    guard_label = ax_map.text(
        -1.3, -1.2, "Guard", fontsize=11, fontweight="bold", color=COLOR_ROT,
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=COLOR_ROT, lw=0.9, alpha=0.92),
        zorder=10,
    )

    (player_marker,) = ax_map.plot(
        [4.0], [3.0], marker="s", markersize=11,
        color=COLOR_HIDDEN, markeredgecolor="white", markeredgewidth=1.6, zorder=10,
    )
    player_label = ax_map.text(
        4.0, 4.1, "Player", fontsize=11, fontweight="bold", color=COLOR_HIDDEN,
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=COLOR_HIDDEN, lw=1.0, alpha=0.94),
        zorder=10,
    )

    # -- Module 3 Persistent Artist Pool (up to 3 Pillars) --
    pillar_artists = []
    for _ in range(MAX_PILLARS):
        circ = Circle(
            (1.0, 2.0), radius=1.2, facecolor=COLOR_COVER_BG,
            edgecolor=COLOR_COVER, linewidth=2.2, alpha=0.68, zorder=3,
        )
        ax_map.add_patch(circ)
        (center_dot,) = ax_map.plot(
            [1.0], [2.0], marker="o", markersize=5.5, color=COLOR_COVER, zorder=6
        )
        p_label = ax_map.text(
            1.0, 3.8, "P1", fontsize=11, fontweight="bold", color=COLOR_COVER,
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=COLOR_COVER, lw=0.9, alpha=0.92),
            zorder=10,
        )
        (w_line,) = ax_map.plot(
            [0.0, 1.0], [0.0, 2.0], linestyle="--", linewidth=1.8,
            color=COLOR_COVER, alpha=0.8, zorder=5,
        )
        w_label = ax_map.text(
            0.5, 1.2, "w", fontsize=11, fontweight="bold", style="italic",
            color=COLOR_COVER, ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
            zorder=9,
        )
        (ext_line,) = ax_map.plot(
            [], [], linestyle=":", linewidth=1.4, color="#64748B", zorder=4
        )
        (z_line,) = ax_map.plot(
            [], [], linestyle="-", linewidth=2.8, color=COLOR_COVER, zorder=7
        )
        (proj_marker,) = ax_map.plot(
            [], [], marker="D", markersize=7.5, color=COLOR_COVER,
            markeredgecolor="white", markeredgewidth=1.0, linestyle="None", zorder=8,
        )
        (right_angle_line,) = ax_map.plot(
            [], [], linestyle="-", linewidth=1.3, color=COLOR_COVER, zorder=7
        )
        proj_label = ax_map.text(
            0.0, 0.0, "proj_w", fontsize=11, fontweight="bold", color=COLOR_COVER,
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
            zorder=9,
        )
        z_label = ax_map.text(
            0.0, 0.0, "||z||", fontsize=11, fontweight="bold", color=COLOR_COVER,
            ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=COLOR_COVER, lw=0.8, alpha=0.94),
            zorder=10,
        )
        pillar_artists.append({
            "circle": circ,
            "center_dot": center_dot,
            "label": p_label,
            "w_line": w_line,
            "w_label": w_label,
            "ext_line": ext_line,
            "z_line": z_line,
            "proj_marker": proj_marker,
            "right_angle_line": right_angle_line,
            "proj_label": proj_label,
            "z_label": z_label,
        })

    # Notice bar directly under the map (for overlap alerts & quick instructions)
    notice_text = fig.text(
        0.025, 0.148, state["notice_msg"],
        fontsize=11, fontweight="bold", color="#334155",
        ha="left", va="center",
    )

    # -------------------------------------------------------------------------
    # 3. RIGHT SIDE: VIEW BUTTONS, CONCEPT MATH PANEL & PRESETS
    # -------------------------------------------------------------------------
    view_specs = [
        ("rotation", "1 Rotation", [0.490, 0.794, 0.114, 0.050], COLOR_ROT, COLOR_ROT_BG),
        ("cone", "2 Vision Cone", [0.610, 0.794, 0.138, 0.050], COLOR_CONE, COLOR_CONE_BG),
        ("cover", "3 Cover", [0.754, 0.794, 0.104, 0.050], COLOR_COVER, COLOR_COVER_BG),
        ("all", "Show All", [0.864, 0.794, 0.116, 0.050], COLOR_ALL, COLOR_ALL_BG),
    ]
    view_buttons = {}
    for mode_key, label, rect, accent_col, bg_col in view_specs:
        ax_vb = fig.add_axes(rect)
        btn = Button(ax_vb, label, color="#F8FAFC", hovercolor=bg_col)
        btn.label.set_fontsize(11)
        btn.label.set_fontweight("bold")
        view_buttons[mode_key] = (btn, ax_vb, accent_col, bg_col)

    # Concept Math Panel
    ax_math = fig.add_axes([0.490, 0.220, 0.490, 0.556])
    ax_math.set_xticks([])
    ax_math.set_yticks([])
    ax_math.set_facecolor("#F8FAFC")
    for spine in ax_math.spines.values():
        spine.set_edgecolor("#CBD5E1")
        spine.set_linewidth(1.6)

    panel_title_text = ax_math.text(
        0.03, 0.955, "", ha="left", va="top",
        fontsize=12.5, fontweight="bold", color="#0F172A",
        transform=ax_math.transAxes,
    )
    panel_explain_text = ax_math.text(
        0.03, 0.875, "", ha="left", va="top",
        fontsize=11, style="italic", color="#334155",
        transform=ax_math.transAxes,
    )
    ax_math.axhline(0.755, xmin=0.03, xmax=0.97, color="#CBD5E1", linewidth=1.0)
    panel_math_text = ax_math.text(
        0.03, 0.720, "", ha="left", va="top",
        family="monospace", fontsize=11, linespacing=1.36, color="#0F172A",
        transform=ax_math.transAxes,
    )

    # 3 Preset Buttons under the Concept Panel
    ax_p1 = fig.add_axes([0.490, 0.150, 0.144, 0.050])
    ax_p2 = fig.add_axes([0.638, 0.150, 0.146, 0.050])
    ax_p3 = fig.add_axes([0.788, 0.150, 0.192, 0.050])

    btn_p1 = Button(ax_p1, "Preset 1: Hidden", color=COLOR_HIDDEN_BG, hovercolor="#BBF7D0")
    btn_p2 = Button(ax_p2, "Preset 2: Spotted", color=COLOR_SPOTTED_BG, hovercolor="#FECACA")
    btn_p3 = Button(ax_p3, "Preset 3: Outside Cone", color=COLOR_OUT_CONE_BG, hovercolor="#BAE6FD")
    for btn, col in ((btn_p1, COLOR_HIDDEN), (btn_p2, COLOR_SPOTTED), (btn_p3, COLOR_OUT_CONE)):
        btn.label.set_fontsize(11)
        btn.label.set_fontweight("bold")
        btn.label.set_color(col)

    # -------------------------------------------------------------------------
    # 4. BOTTOM CONTROL BAR: 2 SLIDERS + PATROL + ADD/REMOVE PILLAR
    # -------------------------------------------------------------------------
    divider_ax = fig.add_axes([0.02, 0.126, 0.96, 0.004])
    divider_ax.set_axis_off()
    divider_ax.axhline(0.5, color="#CBD5E1", linewidth=1.2)

    ax_sl_angle = fig.add_axes([0.105, 0.080, 0.310, 0.030])
    ax_sl_radius = fig.add_axes([0.625, 0.080, 0.285, 0.030])

    sl_angle = Slider(
        ax_sl_angle, "Angle  ", 0.0, 360.0, valinit=state["angle_deg"],
        valfmt="%0.1f°", color=COLOR_ROT, initcolor="none",
    )
    sl_radius = Slider(
        ax_sl_radius, "Radius (P1)  ", MIN_RADIUS, MAX_RADIUS,
        valinit=state["pillars"][0]["radius"], valstep=0.1,
        valfmt="%0.1f", color=COLOR_COVER, initcolor="none",
    )
    for sl in (sl_angle, sl_radius):
        sl.label.set_fontsize(11)
        sl.label.set_fontweight("bold")
        sl.label.set_color("#0F172A")
        sl.valtext.set_fontsize(11)
        sl.valtext.set_color("#0F172A")

    ax_patrol = fig.add_axes([0.020, 0.016, 0.155, 0.048])
    ax_add_p = fig.add_axes([0.188, 0.016, 0.155, 0.048])
    ax_rem_p = fig.add_axes([0.356, 0.016, 0.175, 0.048])

    btn_patrol = Button(ax_patrol, "Play Patrol", color=COLOR_ROT_BG, hovercolor="#BFDBFE")
    btn_add_p = Button(ax_add_p, "+ Add Pillar", color=COLOR_COVER_BG, hovercolor="#E9D5FF")
    btn_rem_p = Button(ax_rem_p, "- Remove Pillar", color="#F1F5F9", hovercolor="#E2E8F0")

    btn_patrol.label.set_fontsize(11)
    btn_patrol.label.set_fontweight("bold")
    btn_patrol.label.set_color(COLOR_ROT)
    btn_add_p.label.set_fontsize(11)
    btn_add_p.label.set_fontweight("bold")
    btn_add_p.label.set_color(COLOR_COVER)
    btn_rem_p.label.set_fontsize(11)
    btn_rem_p.label.set_fontweight("bold")
    btn_rem_p.label.set_color("#334155")

    pillar_status_text = fig.text(
        0.555, 0.040, "", fontsize=11, fontweight="bold", color="#334155",
        ha="left", va="center",
    )

    # -------------------------------------------------------------------------
    # HELPER FUNCTIONS FOR NOTICE, PATROL & ARTIST UPDATES
    # -------------------------------------------------------------------------

    # Collect all dynamic map artists so blitting can redraw only what moves
    dynamic_map_artists = [
        range_circle, cone_wedge, aim_guide_line, los_line,
        f0_line, f0_label, theta_arc_line, theta_label,
        d_hat_arrow, d_label, d_hat_label,
        f_arrow, f_tip_handle, f_label,
        guard_marker, guard_label, player_marker, player_label,
    ]
    for art in pillar_artists:
        dynamic_map_artists.extend([
            art["circle"], art["ext_line"], art["w_line"], art["center_dot"],
            art["z_line"], art["right_angle_line"], art["proj_marker"],
            art["w_label"], art["proj_label"], art["z_label"], art["label"],
        ])

    def capture_map_background():
        """Cache the static map background (grid, ticks, spines) for smooth blitting."""
        for artist in dynamic_map_artists:
            artist.set_animated(True)
        fig.canvas.draw()
        state["bg_map"] = fig.canvas.copy_from_bbox(ax_map.bbox)
        for artist in dynamic_map_artists:
            artist.set_animated(False)
        for artist in dynamic_map_artists:
            if artist.get_visible():
                ax_map.draw_artist(artist)
        fig.canvas.blit(ax_map.bbox)

    def blit_fast_frame(verdict_changed, redraw_math=True, redraw_angle_slider=False):
        """Redraw only the changed regions via blitting (~20 ms vs ~480 ms full draw)."""
        if state["bg_map"] is None:
            capture_map_background()
            return
        renderer = fig.canvas.get_renderer()

        # 1. Blit 2D map over cached static grid/ticks
        fig.canvas.restore_region(state["bg_map"])
        for artist in dynamic_map_artists:
            if artist.get_visible():
                ax_map.draw_artist(artist)
        fig.canvas.blit(ax_map.bbox)

        # 2. Update angle slider bar when patrolling or dragging aim arrow
        if redraw_angle_slider:
            ax_sl_angle.draw(renderer)
            fig.canvas.blit(ax_sl_angle.bbox)

        # 3. Redraw status banner & checklist immediately whenever verdict changes
        if verdict_changed:
            ax_banner.draw(renderer)
            fig.canvas.blit(ax_banner.bbox)
            ax_check.draw(renderer)
            fig.canvas.blit(ax_check.bbox)

        # 4. Redraw math panel when requested (throttled during rapid patrol ticks)
        if redraw_math:
            ax_math.draw(renderer)
            fig.canvas.blit(ax_math.bbox)

    def set_notice(msg, is_warning=False):
        state["notice_msg"] = msg
        state["notice_is_warning"] = is_warning
        notice_text.set_text(msg)
        notice_text.set_color("#B91C1C" if is_warning else "#334155")

    def stop_patrol():
        if state["patrol_active"]:
            state["patrol_active"] = False
            patrol_timer.stop()
            btn_patrol.label.set_text("Play Patrol")
            btn_patrol.color = COLOR_ROT_BG
            ax_patrol.set_facecolor(COLOR_ROT_BG)
            update_visuals(fast=False)

    def refresh_view_buttons():
        for mode_key, (btn, ax_vb, accent_col, bg_col) in view_buttons.items():
            is_active = (state["view_mode"] == mode_key)
            if is_active:
                btn.color = accent_col
                ax_vb.set_facecolor(accent_col)
                btn.label.set_color("white")
            else:
                btn.color = "#F8FAFC"
                ax_vb.set_facecolor("#F8FAFC")
                btn.label.set_color(accent_col)
            for spine in ax_vb.spines.values():
                spine.set_edgecolor(accent_col)
                spine.set_linewidth(2.0 if is_active else 1.1)

    def update_visuals(fast=False, redraw_math=True, redraw_angle_slider=False):
        """
        Recompute the 3 Linear Algebra modules and update existing plot artists
        in place (no ax_map.clear()), keeping patrol and dragging smooth.
        """
        angle_deg = wrap_angle_deg(state["angle_deg"])
        state["angle_deg"] = angle_deg
        player_pos = state["player_pos"]
        pillars = state["pillars"]
        sel_idx = min(state["selected_pillar"], len(pillars) - 1)
        state["selected_pillar"] = sel_idx
        mode = state["view_mode"]

        results = run_detection_pipeline(angle_deg, player_pos, pillars)
        verdict_changed = (results["checklist_text"] != state["last_verdict"])
        state["last_verdict"] = results["checklist_text"]
        state["last_results"] = results
        m1 = results["m1"]
        m2 = results["m2"]
        m3_list = results["m3_list"]

        # 1. Update Top Banner & Verdict Checklist
        banner_text.set_text(f"STATUS: {results['verdict']}")
        banner_text.set_color(results["color"])
        ax_banner.set_facecolor(results["banner_bg"])
        for spine in ax_banner.spines.values():
            spine.set_edgecolor(results["color"])

        checklist_text.set_text(results["checklist_text"])
        checklist_text.set_color(results["color"])

        # 2. Update Module 1 Artists (Rotation — Indigo)
        show_rot_detail = (mode == "rotation")
        rot_alpha = 1.0 if mode in ("rotation", "all") else 0.30
        f_vec = m1["f"]

        f_arrow.set_positions((0.0, 0.0), (f_vec[0], f_vec[1]))
        f_arrow.set_alpha(rot_alpha)
        f_tip_handle.set_data([f_vec[0]], [f_vec[1]])
        f_tip_handle.set_alpha(rot_alpha)
        aim_guide_line.set_data([0.0, VISION_RANGE * f_vec[0]], [0.0, VISION_RANGE * f_vec[1]])
        aim_guide_line.set_visible(mode in ("rotation", "cone", "all"))

        f_perp = np.array([-f_vec[1], f_vec[0]])
        if mode == "rotation":
            side = 1.0 if 0.0 < angle_deg < 180.0 else -1.0
        else:
            side = -1.0 if float(np.dot(f_perp, m2["d"])) > EPS else 1.0
        fx_lbl, fy_lbl = clamp_label_pos(
            1.15 * f_vec[0] + side * 0.72 * f_perp[0],
            1.15 * f_vec[1] + side * 0.72 * f_perp[1],
        )
        f_label.set_position((fx_lbl, fy_lbl))
        f_label.set_visible(mode in ("rotation", "cone", "all"))
        f_label.set_alpha(1.0 if mode in ("rotation", "cone", "all") else 0.3)

        # Reference vector f_0 & angle arc theta (shown clearly in Rotation view)
        f0_line.set_visible(show_rot_detail)
        f0_label.set_visible(show_rot_detail)
        if show_rot_detail and angle_deg > 1.0:
            arc_r = 2.0
            arc_thetas = np.linspace(0.0, np.radians(angle_deg), 48)
            theta_arc_line.set_data(arc_r * np.cos(arc_thetas), arc_r * np.sin(arc_thetas))
            theta_arc_line.set_visible(True)
            mid_t = np.radians(angle_deg * 0.5)
            theta_label.set_position(((arc_r + 0.65) * np.cos(mid_t), (arc_r + 0.65) * np.sin(mid_t)))
            theta_label.set_text(f"{angle_deg:.0f}°")
            theta_label.set_visible(True)
        else:
            theta_arc_line.set_visible(False)
            theta_label.set_visible(False)

        # Keep Guard label cleanly opposite facing vector
        if f_vec[0] < -0.25 and f_vec[1] < -0.25:
            guard_label.set_position((-1.55, 1.15))
        else:
            guard_label.set_position((-1.55, -1.25))

        # 3. Update Module 2 Artists (Vision Cone — Burnt Orange)
        cone_visible = mode in ("cone", "all") or (mode == "cover")
        cone_wedge.set_theta1(angle_deg - HALF_FOV_DEG)
        cone_wedge.set_theta2(angle_deg + HALF_FOV_DEG)
        if mode == "cone":
            cone_wedge.set_facecolor(results["cone_fill"])
            cone_wedge.set_edgecolor(COLOR_SPOTTED if results["verdict"] == "SPOTTED!" else COLOR_CONE)
            cone_wedge.set_alpha(0.38)
        elif mode == "all":
            cone_wedge.set_facecolor(results["cone_fill"])
            cone_wedge.set_edgecolor(COLOR_SPOTTED if results["verdict"] == "SPOTTED!" else COLOR_CONE)
            cone_wedge.set_alpha(0.28)
        elif mode == "cover":
            cone_wedge.set_facecolor("#E2E8F0")
            cone_wedge.set_edgecolor("#94A3B8")
            cone_wedge.set_alpha(0.18)
        else:
            # Rotation view: fade cone so rotation matrix geometry stands out
            cone_wedge.set_facecolor("#DBEAFE")
            cone_wedge.set_edgecolor(COLOR_ROT)
            cone_wedge.set_alpha(0.10)
        cone_wedge.set_visible(cone_visible or mode == "rotation")
        range_circle.set_visible(mode == "cone")

        los_line.set_data([0.0, player_pos[0]], [0.0, player_pos[1]])
        los_visible = mode in ("cone", "cover", "all")
        los_line.set_visible(los_visible)
        los_line.set_color(COLOR_CONE if mode == "cone" else results["color"])
        los_line.set_alpha(1.0 if los_visible else 0.15)

        # Unit vector d_hat (highlighted specifically in Vision Cone view)
        show_d_hat = (mode == "cone") and (m2["dist"] >= EPS)
        d_hat_arrow.set_visible(show_d_hat)
        d_hat_label.set_visible(show_d_hat)
        if show_d_hat:
            dh = m2["d_hat"]
            d_hat_arrow.set_positions((0.0, 0.0), (dh[0], dh[1]))
            dh_perp = np.array([-dh[1], dh[0]])
            dh_side = 1.0 if float(np.dot(dh_perp, f_vec)) < 0 else -1.0
            dhx, dhy = clamp_label_pos(1.35 * dh[0] + dh_side * 0.75 * dh_perp[0],
                                       1.35 * dh[1] + dh_side * 0.75 * dh_perp[1])
            d_hat_label.set_position((dhx, dhy))

        # Label 'd' along sight line
        show_d_lbl = mode in ("cone", "cover", "all") and m2["dist"] > 2.2
        d_label.set_visible(show_d_lbl)
        if show_d_lbl:
            d_anchor = 0.65 * player_pos
            d_perp = np.array([m2["d_hat"][1], -m2["d_hat"][0]])
            dx_lbl, dy_lbl = clamp_label_pos(d_anchor[0] + 0.58 * d_perp[0],
                                             d_anchor[1] + 0.58 * d_perp[1])
            d_label.set_position((dx_lbl, dy_lbl))
            d_label.set_color(COLOR_CONE if mode == "cone" else results["color"])

        # Player marker & smart non-overlapping label placement
        player_marker.set_data([player_pos[0]], [player_pos[1]])
        player_color = COLOR_CONE if mode == "cone" else results["color"]
        player_marker.set_color(player_color)
        player_alpha = 0.35 if mode == "rotation" else 1.0
        player_marker.set_alpha(player_alpha)

        # Pick above or below player to stay away from nearby pillars
        cand_above = np.array([player_pos[0] + (0.45 if player_pos[0] < 5.2 else -0.45),
                               player_pos[1] + 1.10])
        cand_below = np.array([player_pos[0] + (0.45 if player_pos[0] < 5.2 else -0.45),
                               player_pos[1] - 1.15])
        if player_pos[1] >= 6.2:
            p_lbl_choice = cand_below
        elif player_pos[1] <= -6.2:
            p_lbl_choice = cand_above
        else:
            min_above = min(float(np.linalg.norm(cand_above - p["pos"])) - p["radius"] for p in pillars)
            min_below = min(float(np.linalg.norm(cand_below - p["pos"])) - p["radius"] for p in pillars)
            p_lbl_choice = cand_above if min_above >= min_below - 0.15 else cand_below

        px_lbl, py_lbl = clamp_label_pos(p_lbl_choice[0], p_lbl_choice[1], xmin=-5.6, xmax=5.6)
        player_label.set_position((px_lbl, py_lbl))
        player_label.set_text(f"Player ({clean_zero(player_pos[0]):.1f}, {clean_zero(player_pos[1]):.1f})")
        player_label.set_color(player_color)
        player_label.get_bbox_patch().set_edgecolor(player_color)
        player_label.set_alpha(player_alpha)

        # 4. Update Module 3 Artists (Pillars & Orthogonal Projection — Purple)
        for i in range(MAX_PILLARS):
            art = pillar_artists[i]
            if i >= len(pillars):
                for obj in art.values():
                    obj.set_visible(False)
                continue

            pillar = pillars[i]
            p_pos = pillar["pos"]
            p_rad = pillar["radius"]
            m3 = m3_list[i]
            is_sel = (i == sel_idx)
            is_blk = m3["is_blocked"]

            # Pillar circle styling (dimmed in Rotation/Cone views so focus stays sharp)
            dim_pillars = mode in ("rotation", "cone")
            art["circle"].center = (p_pos[0], p_pos[1])
            art["circle"].set_radius(p_rad)
            art["circle"].set_visible(True)
            art["center_dot"].set_data([p_pos[0]], [p_pos[1]])
            art["center_dot"].set_visible(True)
            art["label"].set_visible(True)

            if dim_pillars:
                face_c, edge_c, lw, alp = "#E2E8F0", "#94A3B8", 1.3, 0.32
            elif is_blk:
                face_c = "#BBF7D0"
                edge_c = COLOR_COVER if is_sel else COLOR_HIDDEN
                lw = 3.0 if is_sel else 2.4
                alp = 0.72
            elif is_sel:
                face_c, edge_c, lw, alp = COLOR_COVER_BG, COLOR_COVER, 2.8, 0.70
            else:
                face_c, edge_c, lw, alp = "#E2E8F0", "#64748B", 1.8, 0.55

            art["circle"].set_facecolor(face_c)
            art["circle"].set_edgecolor(edge_c)
            art["circle"].set_linewidth(lw)
            art["circle"].set_alpha(alp)
            art["center_dot"].set_color(edge_c)
            art["center_dot"].set_alpha(1.0 if not dim_pillars else 0.35)

            # Pillar label placed just outside the circle away from sight line & other pillars
            if m3["perp_dist"] > EPS:
                outward = m3["z"] / m3["perp_dist"]
            else:
                # Pillar center is directly on the sight line: pick side away from other pillars
                d_perp = np.array([-m2["d_hat"][1], m2["d_hat"][0]]) if m2["dist"] >= EPS else np.array([0.0, 1.0])
                others = [pillars[j]["pos"] for j in range(len(pillars)) if j != i]
                if others:
                    c_pos = p_pos + (p_rad + 0.85) * d_perp
                    c_neg = p_pos - (p_rad + 0.85) * d_perp
                    d_pos = min(float(np.linalg.norm(c_pos - op)) for op in others)
                    d_neg = min(float(np.linalg.norm(c_neg - op)) for op in others)
                    outward = d_perp if d_pos >= d_neg else -d_perp
                else:
                    outward = d_perp
            lbl_dist = p_rad + 0.82
            plx, ply = clamp_label_pos(
                p_pos[0] + outward[0] * lbl_dist,
                p_pos[1] + outward[1] * lbl_dist,
                xmin=-6.2, xmax=6.2, ymin=-7.2, ymax=7.2,
            )
            tag = f"P{i + 1}" + ("*" if is_sel and len(pillars) > 1 else "")
            if is_blk and not dim_pillars and not is_sel:
                tag += " BLOCKING"
            else:
                tag += f" (r={p_rad:.1f})"
            art["label"].set_position((plx, ply))
            art["label"].set_text(tag)
            art["label"].set_color(edge_c if not dim_pillars else "#64748B")
            art["label"].get_bbox_patch().set_edgecolor(edge_c if not dim_pillars else "#CBD5E1")
            art["label"].set_alpha(1.0 if not dim_pillars else 0.45)

            # Projection geometry: show for selected pillar in Cover/All, plus any other blocking pillar
            show_proj = (
                mode in ("cover", "all")
                and m2["dist"] >= EPS
                and (is_sel or is_blk)
            )
            if not show_proj:
                for key in ("w_line", "w_label", "ext_line", "z_line", "proj_marker",
                            "right_angle_line", "proj_label", "z_label"):
                    art[key].set_visible(False)
                continue

            proj_pt = m3["proj_point"]
            proj_col = COLOR_COVER if is_sel else COLOR_HIDDEN

            # Guard -> Pillar vector w (shown in Cover view for the selected pillar)
            show_w = (mode == "cover" and is_sel)
            art["w_line"].set_visible(show_w)
            art["w_label"].set_visible(show_w)
            if show_w:
                art["w_line"].set_data([0.0, p_pos[0]], [0.0, p_pos[1]])
                w_norm = float(np.linalg.norm(p_pos))
                if w_norm > EPS:
                    w_perp = np.array([-p_pos[1], p_pos[0]]) / w_norm
                    art["w_label"].set_position(
                        clamp_label_pos(0.5 * p_pos[0] + 0.55 * w_perp[0],
                                        0.5 * p_pos[1] + 0.55 * w_perp[1])
                    )

            # Dotted extension line if projection falls outside 0 < t < 1
            if m3["t"] < 0.0:
                art["ext_line"].set_data([proj_pt[0], 0.0], [proj_pt[1], 0.0])
                art["ext_line"].set_visible(True)
            elif m3["t"] > 1.0:
                art["ext_line"].set_data([player_pos[0], proj_pt[0]], [player_pos[1], proj_pt[1]])
                art["ext_line"].set_visible(True)
            else:
                art["ext_line"].set_visible(False)

            # Perpendicular offset vector z & projected point proj_w
            art["z_line"].set_data([proj_pt[0], p_pos[0]], [proj_pt[1], p_pos[1]])
            art["z_line"].set_color(proj_col)
            art["z_line"].set_visible(True)

            art["proj_marker"].set_data([proj_pt[0]], [proj_pt[1]])
            art["proj_marker"].set_color(proj_col)
            art["proj_marker"].set_visible(True)

            # Right-angle square proving z perp d
            if m3["perp_dist"] > 0.45:
                sq = min(0.45, m3["perp_dist"] * 0.35, m2["dist"] * 0.25)
                d_u = m2["d_hat"]
                z_u = m3["z"] / m3["perp_dist"]
                along = -d_u if m3["t"] > 0.1 else d_u
                c1 = proj_pt + sq * along
                c2 = c1 + sq * z_u
                c3 = proj_pt + sq * z_u
                art["right_angle_line"].set_data([c1[0], c2[0], c3[0]], [c1[1], c2[1], c3[1]])
                art["right_angle_line"].set_color(proj_col)
                art["right_angle_line"].set_visible(True)
            else:
                art["right_angle_line"].set_visible(False)

            # Detailed text labels (proj_w and ||z||) for the selected pillar (avoid clutter)
            if is_sel and MAP_MIN + 0.3 <= proj_pt[0] <= MAP_MAX - 0.3 and MAP_MIN + 0.3 <= proj_pt[1] <= MAP_MAX - 0.3:
                z_u = (m3["z"] / m3["perp_dist"]) if m3["perp_dist"] > EPS else np.array([0.0, 1.0])
                prx, pry = clamp_label_pos(proj_pt[0] - 0.95 * z_u[0], proj_pt[1] - 0.95 * z_u[1])
                # Avoid colliding with Guard label near lower-left of origin
                if abs(prx - guard_label.get_position()[0]) < 1.8 and abs(pry - guard_label.get_position()[1]) < 1.0:
                    pry -= 1.0
                art["proj_label"].set_position(clamp_label_pos(prx, pry))
                art["proj_label"].set_visible(True)

                z_mid = 0.5 * (proj_pt + p_pos) + 0.35 * z_u
                cand_z_pos = z_mid + 1.15 * m2["d_hat"]
                cand_z_neg = z_mid - 1.35 * m2["d_hat"]
                # Place ||z|| on whichever side of z stays farther from Player, proj_w & other pillars
                avoid_pts = [np.array([px_lbl, py_lbl]), np.array([prx, pry])] + [
                    pillars[j]["pos"] for j in range(len(pillars)) if j != i
                ]
                score_pos = min(float(np.linalg.norm(cand_z_pos - pt)) for pt in avoid_pts)
                score_neg = min(float(np.linalg.norm(cand_z_neg - pt)) for pt in avoid_pts)
                z_choice = cand_z_pos if score_pos >= score_neg else cand_z_neg
                zx, zy = clamp_label_pos(
                    z_choice[0], z_choice[1],
                    xmin=-6.1, xmax=6.1, ymin=-7.2, ymax=7.2,
                )
                art["z_label"].set_position((zx, zy))
                art["z_label"].set_text(f"||z||={m3['perp_dist']:.2f}")
                art["z_label"].set_visible(True)
            else:
                art["proj_label"].set_visible(False)
                art["z_label"].set_visible(False)

        # 5. Update Right Concept Panel
        if (not fast) or redraw_math or verdict_changed:
            title, accent, explanation, body = build_panel_content(results, mode, sel_idx)
            panel_title_text.set_text(title)
            panel_title_text.set_color(accent)
            panel_explain_text.set_text(explanation)
            panel_math_text.set_text(body)
            panel_math_text.set_fontsize(11.0 if mode == "all" else 11.5)
            for spine in ax_math.spines.values():
                spine.set_edgecolor(accent)

        # 6. Update Slider Label & Pillar Status Summary
        if not fast:
            sl_radius.label.set_text(f"Radius (P{sel_idx + 1})  ")
            blocking_summary = results["blocking_names"] if results["any_blocked"] else "None"
            pillar_status_text.set_text(
                f"Pillars: {len(pillars)}/{MAX_PILLARS}   |   "
                f"Selected: P{sel_idx + 1}   |   Blocking: {blocking_summary}"
            )
            refresh_view_buttons()
            state["bg_map"] = None
            fig.canvas.draw_idle()
        else:
            blit_fast_frame(
                verdict_changed=verdict_changed,
                redraw_math=(redraw_math or verdict_changed),
                redraw_angle_slider=redraw_angle_slider,
            )

    # -------------------------------------------------------------------------
    # SLIDER, BUTTON & PATROL CALLBACKS
    # -------------------------------------------------------------------------

    def on_angle_slider(val):
        # Patrol's own slider updates must NOT trigger auto-pause
        if state["patrol_updating_slider"] or state["syncing_sliders"]:
            return
        stop_patrol()
        state["angle_deg"] = wrap_angle_deg(val)
        set_notice("Drag Player, Pillar, or the tip of arrow f directly on the map.")
        update_visuals()

    def on_radius_slider(val):
        if state["syncing_sliders"]:
            return
        idx = state["selected_pillar"]
        pillar = state["pillars"][idx]
        new_r = round(float(val), 1)
        overlaps, who = pillar_overlaps_actor(
            pillar["pos"], new_r, GUARD_POS, state["player_pos"]
        )
        if overlaps:
            set_notice(
                f"Blocked: P{idx + 1} radius {new_r:.1f} would cover the {who}!",
                is_warning=True,
            )
            state["syncing_sliders"] = True
            try:
                sl_radius.set_val(pillar["radius"])
            finally:
                state["syncing_sliders"] = False
            fig.canvas.draw_idle()
            return

        pillar["radius"] = new_r
        set_notice(f"Updated P{idx + 1} radius to {new_r:.1f}.")
        update_visuals()

    def set_view_mode(mode_key):
        state["view_mode"] = mode_key
        update_visuals()

    def apply_preset(preset_key):
        stop_patrol()
        cfg = PRESETS[preset_key]
        state["angle_deg"] = float(cfg["angle_deg"])
        state["player_pos"] = cfg["player_pos"].copy()
        state["pillars"] = [
            {"pos": cfg["pillar_pos"].copy(), "radius": float(cfg["pillar_radius"])}
        ]
        state["selected_pillar"] = 0

        state["syncing_sliders"] = True
        try:
            sl_angle.set_val(state["angle_deg"])
            sl_radius.set_val(state["pillars"][0]["radius"])
        finally:
            state["syncing_sliders"] = False

        set_notice(f"Loaded {cfg['name']}.")
        update_visuals()

    def on_add_pillar(_event=None):
        if len(state["pillars"]) >= MAX_PILLARS:
            set_notice(f"Maximum of {MAX_PILLARS} pillars reached.", is_warning=True)
            fig.canvas.draw_idle()
            return

        new_r = 1.0
        new_pos = find_safe_new_pillar_pos(
            GUARD_POS, state["player_pos"], state["pillars"], new_radius=new_r
        )
        if new_pos is None:
            set_notice(
                "No free space to add a pillar without overlapping Guard, Player, or another pillar.",
                is_warning=True,
            )
            fig.canvas.draw_idle()
            return

        state["pillars"].append({"pos": new_pos, "radius": new_r})
        state["selected_pillar"] = len(state["pillars"]) - 1
        state["syncing_sliders"] = True
        try:
            sl_radius.set_val(new_r)
        finally:
            state["syncing_sliders"] = False

        p_num = len(state["pillars"])
        set_notice(f"Added P{p_num} at ({new_pos[0]:.1f}, {new_pos[1]:.1f}), r={new_r:.1f}.")
        update_visuals()

    def on_remove_pillar(_event=None):
        if len(state["pillars"]) <= 1:
            set_notice("At least 1 pillar must remain in the room.", is_warning=True)
            fig.canvas.draw_idle()
            return

        removed_num = state["selected_pillar"] + 1
        state["pillars"].pop(state["selected_pillar"])
        state["selected_pillar"] = min(state["selected_pillar"], len(state["pillars"]) - 1)
        state["syncing_sliders"] = True
        try:
            sl_radius.set_val(state["pillars"][state["selected_pillar"]]["radius"])
        finally:
            state["syncing_sliders"] = False

        set_notice(f"Removed P{removed_num}. Selected P{state['selected_pillar'] + 1}.")
        update_visuals()

    # Smooth Patrol Timer (~20 FPS, wall-clock sinusoidal sweep +/-60 deg via blitting)
    patrol_timer = fig.canvas.new_timer(interval=50)

    def on_patrol_tick():
        if not state["patrol_active"]:
            return
        elapsed = time.perf_counter() - state["patrol_start_time"]
        phase = elapsed * 1.45  # Full left-right sweep in ~4.3 seconds
        state["patrol_tick_count"] += 1
        swept = wrap_angle_deg(state["patrol_center"] + 60.0 * np.sin(phase))
        state["angle_deg"] = swept

        # Guard ensures patrol updating the slider never triggers auto-pause
        # and drawon=False prevents a slow full-figure redraw on every tick
        state["patrol_updating_slider"] = True
        prev_drawon = sl_angle.drawon
        sl_angle.drawon = False
        try:
            sl_angle.set_val(swept)
        finally:
            sl_angle.drawon = prev_drawon
            state["patrol_updating_slider"] = False

        # Refresh math panel every 4th tick (~5 Hz) or immediately on verdict change
        refresh_math = (state["patrol_tick_count"] % 4 == 0)
        update_visuals(fast=True, redraw_math=refresh_math, redraw_angle_slider=True)

    patrol_timer.add_callback(on_patrol_tick)

    def on_toggle_patrol(_event=None):
        if state["patrol_active"]:
            stop_patrol()
            set_notice("Patrol paused.")
            fig.canvas.draw_idle()
        else:
            state["patrol_active"] = True
            state["patrol_center"] = state["angle_deg"]
            state["patrol_start_time"] = time.perf_counter()
            state["patrol_tick_count"] = 0
            btn_patrol.label.set_text("Pause Patrol")
            btn_patrol.color = "#FEF3C7"
            ax_patrol.set_facecolor("#FEF3C7")
            set_notice(
                f"Patrol running: sweeping ±60° around {state['patrol_center']:.0f}°."
            )
            capture_map_background()
            patrol_timer.start()

    # -------------------------------------------------------------------------
    # DIRECT MOUSE DRAGGING (PLAYER, PILLARS, AND GUARD ARROW TIP f)
    # -------------------------------------------------------------------------

    def on_mouse_press(event):
        if event.inaxes != ax_map or event.button != 1:
            return
        if event.xdata is None or event.ydata is None:
            return

        click = np.array([float(event.xdata), float(event.ydata)])

        # 1. Check Player hit (generous pick radius for effortless dragging)
        if float(np.linalg.norm(click - state["player_pos"])) <= 0.85:
            state["drag_target"] = "player"
            capture_map_background()
            return

        # 2. Check tip of Guard facing arrow f (aim handle)
        f_tip = module1_rotate_guard(state["angle_deg"])["f"]
        if float(np.linalg.norm(click - f_tip)) <= 0.75:
            stop_patrol()
            state["drag_target"] = "aim"
            capture_map_background()
            return

        # 3. Check Pillars (clicking selects the pillar and starts dragging it)
        for idx, pillar in enumerate(state["pillars"]):
            if float(np.linalg.norm(click - pillar["pos"])) <= max(pillar["radius"], 0.85):
                state["drag_target"] = ("pillar", idx)
                if state["selected_pillar"] != idx:
                    state["selected_pillar"] = idx
                    state["syncing_sliders"] = True
                    try:
                        sl_radius.set_val(pillar["radius"])
                    finally:
                        state["syncing_sliders"] = False
                    set_notice(f"Selected P{idx + 1}. Drag to move or adjust Radius slider.")
                    update_visuals(fast=False)
                capture_map_background()
                return

    def on_mouse_move(event):
        target = state["drag_target"]
        if target is None or event.inaxes != ax_map:
            return
        if event.xdata is None or event.ydata is None:
            return

        mx = round(float(np.clip(event.xdata, MAP_MIN, MAP_MAX)), 1)
        my = round(float(np.clip(event.ydata, MAP_MIN, MAP_MAX)), 1)
        cand = np.array([mx, my])

        if target == "player":
            hit_p = player_inside_any_pillar(cand, state["pillars"])
            if hit_p is not None:
                set_notice(
                    f"Blocked move: Player cannot be placed inside P{hit_p}!",
                    is_warning=True,
                )
                fig.canvas.draw_idle()
                return
            state["player_pos"] = cand
            set_notice(f"Moved Player to ({mx:.1f}, {my:.1f}).")
            update_visuals(fast=True, redraw_math=False)

        elif target == "aim":
            vec = np.array([float(event.xdata), float(event.ydata)]) - GUARD_POS
            if float(np.linalg.norm(vec)) < 0.15:
                return
            new_ang = wrap_angle_deg(np.degrees(np.arctan2(vec[1], vec[0])))
            state["angle_deg"] = new_ang
            state["syncing_sliders"] = True
            prev_drawon = sl_angle.drawon
            sl_angle.drawon = False
            try:
                sl_angle.set_val(new_ang)
            finally:
                sl_angle.drawon = prev_drawon
                state["syncing_sliders"] = False
            set_notice(f"Aimed Guard to {new_ang:.1f}°.")
            update_visuals(fast=True, redraw_math=False, redraw_angle_slider=True)

        elif isinstance(target, tuple) and target[0] == "pillar":
            idx = target[1]
            pillar = state["pillars"][idx]
            overlaps, who = pillar_overlaps_actor(
                cand, pillar["radius"], GUARD_POS, state["player_pos"]
            )
            if overlaps:
                set_notice(
                    f"Blocked move: P{idx + 1} cannot cover the {who}!",
                    is_warning=True,
                )
                fig.canvas.draw_idle()
                return
            pillar["pos"] = cand
            set_notice(f"Moved P{idx + 1} to ({mx:.1f}, {my:.1f}).")
            update_visuals(fast=True, redraw_math=False)

    def on_mouse_release(_event):
        if state["drag_target"] is not None:
            state["drag_target"] = None
            update_visuals(fast=False)

    def on_resize(_event):
        state["bg_map"] = None

    # -------------------------------------------------------------------------
    # WIRE ALL EVENTS & INITIAL RENDER
    # -------------------------------------------------------------------------
    sl_angle.on_changed(on_angle_slider)
    sl_radius.on_changed(on_radius_slider)

    for mode_key, (btn, _ax, _c, _bg) in view_buttons.items():
        btn.on_clicked(lambda _ev, mk=mode_key: set_view_mode(mk))

    btn_p1.on_clicked(lambda _ev: apply_preset("preset1"))
    btn_p2.on_clicked(lambda _ev: apply_preset("preset2"))
    btn_p3.on_clicked(lambda _ev: apply_preset("preset3"))

    btn_patrol.on_clicked(on_toggle_patrol)
    btn_add_p.on_clicked(on_add_pillar)
    btn_rem_p.on_clicked(on_remove_pillar)

    fig.canvas.mpl_connect("button_press_event", on_mouse_press)
    fig.canvas.mpl_connect("motion_notify_event", on_mouse_move)
    fig.canvas.mpl_connect("button_release_event", on_mouse_release)
    fig.canvas.mpl_connect("resize_event", on_resize)

    update_visuals()

    # Keep all references alive (widgets + timer + test hooks)
    controls = {
        "state": state,
        "ax_map": ax_map,
        "sliders": (sl_angle, sl_radius),
        "view_buttons": view_buttons,
        "preset_buttons": (btn_p1, btn_p2, btn_p3),
        "action_buttons": (btn_patrol, btn_add_p, btn_rem_p),
        "patrol_timer": patrol_timer,
        "apply_preset": apply_preset,
        "set_view_mode": set_view_mode,
        "on_add_pillar": on_add_pillar,
        "on_remove_pillar": on_remove_pillar,
        "on_toggle_patrol": on_toggle_patrol,
        "update_visuals": update_visuals,
    }
    return fig, controls


if __name__ == "__main__":
    _fig, _controls = create_simulator()
    plt.show()
