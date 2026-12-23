"""
Stealth Game Enemy Vision & Cover Simulator (ES205 Linear Algebra)
==================================================================
An interactive 2D stealth-detection simulator demonstrating three core
Linear Algebra concepts executed in sequence:
  - Module 1 (Student 1): 2D Orthogonal Rotation Matrix
  - Module 2 (Student 2): Dot Product & Unit Vectors (Vision Cone)
  - Module 3 (Student 3): Orthogonal Projection & Vector Decomposition (Cover)

Dependencies: numpy, matplotlib
Run with:     python stealth_vision_sim.py
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge
from matplotlib.widgets import Button, Slider


# =============================================================================
# GLOBAL CONSTANTS & VERIFICATION PRESETS
# =============================================================================

GUARD_POS = np.array([0.0, 0.0])  # Guard is fixed at the origin (0, 0)
VISION_RANGE = 7.0                # Maximum sight distance
FOV_DEG = 90.0                    # Total field of view (degrees)
HALF_FOV_DEG = FOV_DEG / 2.0      # 45 degrees -> cos(45 deg) ~= 0.7071
EPS = 1e-9                        # Small tolerance for floating-point boundaries

PRESETS = {
    "preset1": {
        "name": "Preset 1: Hidden",
        "angle_deg": 0.0,
        "player_x": 4.0,
        "player_y": 3.0,
        "pillar_x": 1.0,
        "pillar_y": 2.0,
        "pillar_radius": 1.2,
    },
    "preset2": {
        "name": "Preset 2: Spotted",
        "angle_deg": 0.0,
        "player_x": 5.0,
        "player_y": 0.0,
        "pillar_x": 1.0,
        "pillar_y": 2.0,
        "pillar_radius": 1.2,
    },
    "preset3": {
        "name": "Preset 3: Outside Cone",
        "angle_deg": 90.0,
        "player_x": 5.0,
        "player_y": 0.0,
        "pillar_x": 1.0,
        "pillar_y": 2.0,
        "pillar_radius": 1.2,
    },
}


# =============================================================================
# HELPER FUNCTIONS FOR CLEAN DISPLAY
# =============================================================================

def clean_zero(value):
    """Avoid displaying '-0.00' caused by tiny floating-point rounding errors."""
    return 0.0 if abs(value) < EPS else float(value)


def format_vec(vec, decimals=2):
    """Format a 2D vector cleanly as [x, y]."""
    x = clean_zero(vec[0])
    y = clean_zero(vec[1])
    return f"[{x: .{decimals}f}, {y: .{decimals}f}]"


# =============================================================================
# STUDENT 1 — MODULE 1: 2D ORTHOGONAL ROTATION MATRIX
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
# STUDENT 2 — MODULE 2: DOT PRODUCT & UNIT VECTORS (VISION CONE)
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
# STUDENT 3 — MODULE 3: ORTHOGONAL PROJECTION & VECTOR DECOMPOSITION (COVER)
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
# DETECTION PIPELINE & VERDICT LOGIC
# =============================================================================

def run_detection_pipeline(angle_deg, player_pos, pillar_pos, pillar_radius):
    """Run all three Linear Algebra modules in sequence and return the verdict."""
    m1 = module1_rotate_guard(angle_deg)
    m2 = module2_check_vision_cone(
        GUARD_POS, m1["f"], player_pos, VISION_RANGE, HALF_FOV_DEG
    )
    m3 = module3_check_pillar_cover(
        GUARD_POS, player_pos, pillar_pos, pillar_radius
    )

    if not m2["in_range"]:
        verdict = "SAFE (Out of Range)"
        color = "#546E7A"       # Slate gray-blue
        banner_bg = "#ECEFF1"
        cone_color = "#FFE082"
    elif not m2["in_cone"]:
        verdict = "SAFE (Outside Vision Cone)"
        color = "#1565C0"       # Blue
        banner_bg = "#E3F2FD"
        cone_color = "#FFE082"
    elif m3["is_blocked"]:
        verdict = "HIDDEN (Blocked by Pillar)"
        color = "#2E7D32"       # Green
        banner_bg = "#E8F5E9"
        cone_color = "#FFE082"
    else:
        verdict = "SPOTTED!"
        color = "#C62828"       # Red
        banner_bg = "#FFEBEE"
        cone_color = "#EF9A9A"

    return {
        "m1": m1,
        "m2": m2,
        "m3": m3,
        "verdict": verdict,
        "color": color,
        "banner_bg": banner_bg,
        "cone_color": cone_color,
    }


# =============================================================================
# VISUALIZATION & UI RENDERING
# =============================================================================

def build_math_breakdown_text(results):
    """Format the live Linear Algebra calculations for the right-hand panel."""
    m1 = results["m1"]
    m2 = results["m2"]
    m3 = results["m3"]

    R = m1["R"]
    r00, r01 = clean_zero(R[0, 0]), clean_zero(R[0, 1])
    r10, r11 = clean_zero(R[1, 0]), clean_zero(R[1, 1])

    range_flag = "IN RANGE" if m2["in_range"] else "OUT OF RANGE"
    cone_flag = "IN CONE" if m2["in_cone"] else "OUTSIDE CONE"
    range_cmp = "<=" if m2["in_range"] else ">"
    cone_cmp = ">=" if m2["in_cone"] else "<"

    dist_cmp = "<=" if m3["within_radius"] else ">"
    block_flag = "BLOCKED" if m3["is_blocked"] else "NOT BLOCKED"

    lines = [
        "MODULE 1: 2D ORTHOGONAL ROTATION MATRIX",
        f"  theta = {m1['angle_deg']:5.1f}° ({m1['theta_rad']:.3f} rad),  f_0 = [ 1.00,  0.00]",
        f"  R = [ {r00:6.3f}  {r01:6.3f} ]    f = R @ f_0 = {format_vec(m1['f'], 3)}",
        f"      [ {r10:6.3f}  {r11:6.3f} ]    R^T R = I,  ||f|| = {m1['f_norm']:.3f}",
        "-" * 61,
        "MODULE 2: DOT PRODUCT & UNIT VECTORS (VISION CONE)",
        f"  d     = player - guard = {format_vec(m2['d'])}",
        f"  ||d|| = {m2['dist']:5.2f} {range_cmp} {m2['vision_range']:.2f} (range)     -> {range_flag}",
        f"  d_hat = d / ||d||      = {format_vec(m2['d_hat'], 3)}",
        f"  f · d_hat = {m2['dot_val']:6.3f} {cone_cmp} {m2['cos_threshold']:.3f} (cos 45°) -> {cone_flag}",
        f"  angle(f, d) = {m2['angle_between_deg']:5.1f}°  (half-FOV = {m2['half_fov_deg']:.0f}°)",
        "-" * 61,
        "MODULE 3: ORTHOGONAL PROJECTION & COVER",
        f"  w      = pillar - guard  = {format_vec(m3['w'])}",
        f"  t      = (w · d)/(d · d) = {m3['t']:6.3f}  -> {m3['t_location']}",
        f"  proj_w = t * d           = {format_vec(m3['proj_w'])}",
        f"  z      = w - proj_w      = {format_vec(m3['z'])}  (proj_w · z = {clean_zero(m3['ortho_dot']):.2f})",
        f"  ||z||  = {m3['perp_dist']:5.2f} {dist_cmp} {m3['pillar_radius']:.2f} (radius r)  -> {block_flag}",
        "-" * 61,
    ]
    return "\n".join(lines)


def clamp_label_pos(x, y, xmin=-1.85, xmax=7.85, ymin=-1.85, ymax=7.85):
    """Keep text annotations neatly inside the 2D room axes bounds."""
    return (min(max(x, xmin), xmax), min(max(y, ymin), ymax))


def draw_map(ax_map, player_pos, pillar_pos, pillar_radius, results):
    """Draw the interactive 2D top-down room and all geometric vectors."""
    m1 = results["m1"]
    m2 = results["m2"]
    m3 = results["m3"]

    ax_map.clear()
    ax_map.set_xlim(-2.0, 8.0)
    ax_map.set_ylim(-2.0, 8.0)
    ax_map.set_aspect("equal", adjustable="box")
    ax_map.set_xticks(np.arange(-2, 9, 1))
    ax_map.set_yticks(np.arange(-2, 9, 1))
    ax_map.grid(True, linestyle="--", linewidth=0.6, color="#D5DBDB", alpha=0.85, zorder=0)
    ax_map.axhline(0.0, color="#B0BEC5", linewidth=0.9, zorder=1)
    ax_map.axvline(0.0, color="#B0BEC5", linewidth=0.9, zorder=1)
    ax_map.set_xlabel("X coordinate", fontsize=9.5, fontweight="bold", color="#2C3E50")
    ax_map.set_ylabel("Y coordinate", fontsize=9.5, fontweight="bold", color="#2C3E50")
    ax_map.set_title(
        "Interactive 2D Room  (Click map to move Player)",
        fontsize=10.5,
        fontweight="bold",
        color="#1A252F",
        pad=8,
    )

    # 1. Shaded 90-degree vision cone wedge anchored at Guard
    theta1 = m1["angle_deg"] - HALF_FOV_DEG
    theta2 = m1["angle_deg"] + HALF_FOV_DEG
    cone_wedge = Wedge(
        center=(GUARD_POS[0], GUARD_POS[1]),
        r=VISION_RANGE,
        theta1=theta1,
        theta2=theta2,
        facecolor=results["cone_color"],
        edgecolor="#D4AC0D" if results["verdict"] != "SPOTTED!" else "#C62828",
        alpha=0.32,
        linewidth=1.4,
        linestyle="-",
        zorder=2,
    )
    ax_map.add_patch(cone_wedge)

    # 2. Pillar circle (cover obstacle)
    pillar_edge = "#1B5E20" if m3["is_blocked"] else "#455A64"
    pillar_face = "#A5D6A7" if m3["is_blocked"] else "#CFD8DC"
    pillar_circle = Circle(
        (pillar_pos[0], pillar_pos[1]),
        radius=pillar_radius,
        facecolor=pillar_face,
        edgecolor=pillar_edge,
        linewidth=2.0,
        alpha=0.65,
        zorder=3,
    )
    ax_map.add_patch(pillar_circle)
    ax_map.plot(pillar_pos[0], pillar_pos[1], "o", color=pillar_edge, markersize=5, zorder=6)

    # 3. Line of sight d (dashed line from Guard to Player)
    los_color = results["color"]
    ax_map.plot(
        [GUARD_POS[0], player_pos[0]],
        [GUARD_POS[1], player_pos[1]],
        linestyle="--",
        linewidth=1.8,
        color=los_color,
        zorder=4,
    )

    # 4. Orthogonal projection visual proof (proj_w and perpendicular z)
    proj_pt = m3["proj_point"]
    if m2["dist"] >= EPS:
        # If proj_w lies outside the Guard->Player segment, draw a faint dotted extension
        if m3["t"] < 0.0:
            ax_map.plot(
                [proj_pt[0], GUARD_POS[0]],
                [proj_pt[1], GUARD_POS[1]],
                linestyle=":",
                linewidth=1.2,
                color="#78909C",
                zorder=3,
            )
        elif m3["t"] > 1.0:
            ax_map.plot(
                [player_pos[0], proj_pt[0]],
                [player_pos[1], proj_pt[1]],
                linestyle=":",
                linewidth=1.2,
                color="#78909C",
                zorder=3,
            )

        # Draw distinct perpendicular vector z from proj_w to Pillar center
        z_color = "#E65100"  # High-contrast deep orange
        ax_map.plot(
            [proj_pt[0], pillar_pos[0]],
            [proj_pt[1], pillar_pos[1]],
            linestyle="-",
            linewidth=2.4,
            color=z_color,
            zorder=6,
        )

        # Mark projected point proj_w on the sight line
        ax_map.plot(
            proj_pt[0],
            proj_pt[1],
            marker="D",
            color="#6A1B9A",
            markeredgecolor="white",
            markeredgewidth=0.8,
            markersize=6.5,
            zorder=7,
        )

        # Draw small right-angle square at proj_w to prove z perp d
        if m3["perp_dist"] > 0.25:
            sq_size = min(0.28, m3["perp_dist"] * 0.35, m2["dist"] * 0.25)
            d_unit = m2["d_hat"]
            z_unit = m3["z"] / m3["perp_dist"]
            # Orient square toward guard if t > 0, else toward player
            dir_along = -d_unit if m3["t"] > 0.1 else d_unit
            c1 = proj_pt + sq_size * dir_along
            c2 = c1 + sq_size * z_unit
            c3 = proj_pt + sq_size * z_unit
            ax_map.plot(
                [c1[0], c2[0], c3[0]],
                [c1[1], c2[1], c3[1]],
                color="#6A1B9A",
                linewidth=1.1,
                zorder=6,
            )

        # Label proj_w neatly on the opposite side of the sight line from z
        if m3["perp_dist"] > EPS:
            z_unit = m3["z"] / m3["perp_dist"]
            proj_x = proj_pt[0] - 0.62 * z_unit[0]
            proj_y = proj_pt[1] - 0.62 * z_unit[1]
        else:
            proj_x = proj_pt[0]
            proj_y = proj_pt[1] - 0.62

        # Keep proj_w label clear of the Guard label near the origin
        if proj_x < 0.25 and -1.25 < proj_y < 0.0:
            proj_y = -1.38
        elif proj_x < 1.35 and proj_y < 0.1:
            proj_x += 0.30
        proj_lbl_pos = clamp_label_pos(proj_x, proj_y, xmin=-1.2, xmax=7.1, ymin=-1.6, ymax=7.5)

        if -1.9 <= proj_pt[0] <= 7.9 and -1.9 <= proj_pt[1] <= 7.9:
            ax_map.text(
                proj_lbl_pos[0],
                proj_lbl_pos[1],
                "proj_w",
                fontsize=8.2,
                fontweight="bold",
                color="#6A1B9A",
                ha="center",
                va="center",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.84),
                zorder=9,
            )

        # Label ||z|| near midpoint of z, nudged along d_hat and clamped safely inside box
        z_mid = 0.5 * (proj_pt + pillar_pos)
        if m3["perp_dist"] > 0.15:
            nudge = 0.55 * m2["d_hat"]
            z_lbl_pos = clamp_label_pos(
                z_mid[0] + nudge[0], z_mid[1] + nudge[1], xmin=-0.9, xmax=6.85, ymin=-1.6, ymax=7.5
            )
        else:
            z_lbl_pos = clamp_label_pos(
                z_mid[0] - 0.85, z_mid[1] + 0.55, xmin=-0.9, xmax=6.85, ymin=-1.6, ymax=7.5
            )

        ax_map.text(
            z_lbl_pos[0],
            z_lbl_pos[1],
            f"||z||={m3['perp_dist']:.2f}",
            fontsize=8.0,
            fontweight="bold",
            color=z_color,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=z_color, lw=0.7, alpha=0.92),
            zorder=9,
        )

    # 5. Bold arrow for Guard facing unit vector f (length = 1.0)
    f_vec = m1["f"]
    ax_map.annotate(
        "",
        xy=(GUARD_POS[0] + f_vec[0], GUARD_POS[1] + f_vec[1]),
        xytext=(GUARD_POS[0], GUARD_POS[1]),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.35,head_length=0.5",
            color="#1A237E",
            lw=2.6,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=8,
    )
    # Place 'f' label cleanly beside the arrow, opposite the sight line d
    f_perp = np.array([-f_vec[1], f_vec[0]])
    side = -1.0 if float(np.dot(f_perp, m2["d"])) > EPS else 1.0
    f_lbl_pos = clamp_label_pos(
        0.52 * f_vec[0] + side * 0.42 * f_perp[0],
        0.52 * f_vec[1] + side * 0.42 * f_perp[1],
    )
    ax_map.text(
        f_lbl_pos[0],
        f_lbl_pos[1],
        "f",
        fontsize=9.5,
        fontweight="bold",
        style="italic",
        color="#1A237E",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
        zorder=9,
    )

    # 6. Guard marker at origin (0, 0)
    ax_map.plot(
        GUARD_POS[0],
        GUARD_POS[1],
        marker="o",
        color="#1A237E",
        markeredgecolor="white",
        markeredgewidth=1.4,
        markersize=10.5,
        zorder=8,
    )
    # Keep Guard label cleanly in the lower-left (or upper-left if f aims down-left)
    if f_vec[0] < -0.25 and f_vec[1] < -0.25:
        g_lbl_pos = (-0.82, 0.72)
    else:
        g_lbl_pos = (-0.82, -0.78)
    ax_map.text(
        g_lbl_pos[0],
        g_lbl_pos[1],
        "Guard (0, 0)",
        fontsize=8.5,
        fontweight="bold",
        color="#1A237E",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#C5CAE9", lw=0.8, alpha=0.92),
        zorder=9,
    )

    # 7. Player marker & coordinate label
    ax_map.plot(
        player_pos[0],
        player_pos[1],
        marker="s",
        color=results["color"],
        markeredgecolor="white",
        markeredgewidth=1.4,
        markersize=10.0,
        zorder=8,
    )
    p_dy = 0.55 if player_pos[1] < 6.7 else -0.60
    p_dx = 0.0 if player_pos[0] < 6.0 else -0.55
    p_lbl_pos = clamp_label_pos(player_pos[0] + p_dx, player_pos[1] + p_dy, xmin=-1.2, xmax=6.8)
    ax_map.text(
        p_lbl_pos[0],
        p_lbl_pos[1],
        f"Player ({clean_zero(player_pos[0]):.1f}, {clean_zero(player_pos[1]):.1f})",
        fontsize=8.5,
        fontweight="bold",
        color=results["color"],
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=results["color"], lw=0.9, alpha=0.92),
        zorder=9,
    )

    # 8. Pillar label with radius, placed just outside the circle away from proj_w
    if m3["perp_dist"] > EPS:
        outward = m3["z"] / m3["perp_dist"]
    else:
        outward = np.array([0.0, 1.0])
    # Prefer placing above or along outward normal, outside the circle edge
    pillar_lbl_dist = pillar_radius + 0.42
    pil_lbl_pos = clamp_label_pos(
        pillar_pos[0] + outward[0] * pillar_lbl_dist,
        pillar_pos[1] + outward[1] * pillar_lbl_dist,
        xmin=-1.2,
        xmax=7.0,
        ymin=-1.4,
        ymax=7.5,
    )
    ax_map.text(
        pil_lbl_pos[0],
        pil_lbl_pos[1],
        f"Pillar (r={pillar_radius:.1f})",
        fontsize=8.3,
        fontweight="bold",
        color=pillar_edge,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=pillar_edge, lw=0.8, alpha=0.90),
        zorder=9,
    )

    # 9. Label the sight line 'd' cleanly near 72% along Guard->Player if space permits
    if m2["dist"] > 1.8:
        d_anchor = 0.72 * player_pos
        d_perp = np.array([m2["d_hat"][1], -m2["d_hat"][0]])
        d_lbl_pos = clamp_label_pos(d_anchor[0] + 0.34 * d_perp[0], d_anchor[1] + 0.34 * d_perp[1])
        ax_map.text(
            d_lbl_pos[0],
            d_lbl_pos[1],
            "d",
            fontsize=9.0,
            fontweight="bold",
            style="italic",
            color=los_color,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
            zorder=8,
        )


def create_simulator():
    """Build the complete Matplotlib figure, controls, and interactive callbacks."""
    fig = plt.figure(figsize=(13, 7), facecolor="white")
    if fig.canvas.manager is not None:
        fig.canvas.manager.set_window_title(
            "ES205 Linear Algebra — Stealth Game Enemy Vision & Cover Simulator"
        )

    # -------------------------------------------------------------------------
    # TOP STATUS BANNER
    # -------------------------------------------------------------------------
    ax_banner = fig.add_axes([0.03, 0.914, 0.94, 0.064])
    ax_banner.set_xticks([])
    ax_banner.set_yticks([])
    ax_banner.set_facecolor("#E8F5E9")
    for spine in ax_banner.spines.values():
        spine.set_edgecolor("#2E7D32")
        spine.set_linewidth(1.8)
    banner_text = ax_banner.text(
        0.5,
        0.5,
        "",
        ha="center",
        va="center",
        fontsize=14,
        fontweight="bold",
        color="#2E7D32",
        transform=ax_banner.transAxes,
    )

    # -------------------------------------------------------------------------
    # LEFT PANEL: INTERACTIVE 2D MAP
    # -------------------------------------------------------------------------
    ax_map = fig.add_axes([0.055, 0.305, 0.35, 0.555])

    # -------------------------------------------------------------------------
    # RIGHT PANEL: LIVE LINEAR ALGEBRA BREAKDOWN
    # -------------------------------------------------------------------------
    ax_math = fig.add_axes([0.43, 0.275, 0.54, 0.610])
    ax_math.set_xticks([])
    ax_math.set_yticks([])
    ax_math.set_facecolor("#F8FAFC")
    for spine in ax_math.spines.values():
        spine.set_edgecolor("#CBD5E1")
        spine.set_linewidth(1.4)

    ax_math.text(
        0.028,
        0.955,
        "Live Linear Algebra Calculations",
        ha="left",
        va="top",
        fontsize=10.8,
        fontweight="bold",
        color="#0F172A",
        transform=ax_math.transAxes,
    )
    math_text = ax_math.text(
        0.028,
        0.885,
        "",
        ha="left",
        va="top",
        family="monospace",
        fontsize=8.7,
        linespacing=1.42,
        color="#1E293B",
        transform=ax_math.transAxes,
    )
    math_verdict_text = ax_math.text(
        0.028,
        0.065,
        "",
        ha="left",
        va="center",
        family="monospace",
        fontsize=9.6,
        fontweight="bold",
        color="#2E7D32",
        transform=ax_math.transAxes,
    )

    # -------------------------------------------------------------------------
    # BOTTOM CONTROL BAR: 6 SLIDERS + 3 PRESET BUTTONS
    # -------------------------------------------------------------------------
    # Subtle divider line separating workspace from controls
    divider_ax = fig.add_axes([0.03, 0.228, 0.94, 0.004])
    divider_ax.set_axis_off()
    divider_ax.axhline(0.5, color="#E2E8F0", linewidth=1.2)

    fig.text(
        0.035, 0.205, "Simulation Parameters", fontsize=9.2, fontweight="bold", color="#334155"
    )
    fig.text(
        0.78, 0.205, "Verification Presets", fontsize=9.2, fontweight="bold", color="#334155"
    )

    init = PRESETS["preset1"]

    # Column 1 Sliders (Guard Angle, Player X, Player Y)
    ax_sl_angle = fig.add_axes([0.155, 0.152, 0.200, 0.026])
    ax_sl_px = fig.add_axes([0.155, 0.098, 0.200, 0.026])
    ax_sl_py = fig.add_axes([0.155, 0.044, 0.200, 0.026])

    # Column 2 Sliders (Pillar X, Pillar Y, Pillar Radius)
    ax_sl_cx = fig.add_axes([0.515, 0.152, 0.200, 0.026])
    ax_sl_cy = fig.add_axes([0.515, 0.098, 0.200, 0.026])
    ax_sl_cr = fig.add_axes([0.515, 0.044, 0.200, 0.026])

    sl_angle = Slider(
        ax_sl_angle, "Guard Angle  ", 0.0, 360.0, valinit=init["angle_deg"],
        valstep=1.0, valfmt="%0.0f°", color="#3949AB", initcolor="none"
    )
    sl_px = Slider(
        ax_sl_px, "Player X  ", -1.0, 7.0, valinit=init["player_x"],
        valstep=0.1, valfmt="%0.1f", color="#1E88E5", initcolor="none"
    )
    sl_py = Slider(
        ax_sl_py, "Player Y  ", -1.0, 7.0, valinit=init["player_y"],
        valstep=0.1, valfmt="%0.1f", color="#1E88E5", initcolor="none"
    )
    sl_cx = Slider(
        ax_sl_cx, "Pillar X  ", -1.0, 7.0, valinit=init["pillar_x"],
        valstep=0.1, valfmt="%0.1f", color="#546E7A", initcolor="none"
    )
    sl_cy = Slider(
        ax_sl_cy, "Pillar Y  ", -1.0, 7.0, valinit=init["pillar_y"],
        valstep=0.1, valfmt="%0.1f", color="#546E7A", initcolor="none"
    )
    sl_cr = Slider(
        ax_sl_cr, "Pillar Radius  ", 0.3, 2.5, valinit=init["pillar_radius"],
        valstep=0.1, valfmt="%0.1f", color="#546E7A", initcolor="none"
    )

    for slider in (sl_angle, sl_px, sl_py, sl_cx, sl_cy, sl_cr):
        slider.label.set_fontsize(8.8)
        slider.label.set_color("#1E293B")
        slider.valtext.set_fontsize(8.6)
        slider.valtext.set_color("#1E293B")

    # Right-side Verification Preset Buttons
    ax_btn1 = fig.add_axes([0.78, 0.146, 0.19, 0.038])
    ax_btn2 = fig.add_axes([0.78, 0.092, 0.19, 0.038])
    ax_btn3 = fig.add_axes([0.78, 0.038, 0.19, 0.038])

    btn1 = Button(ax_btn1, "Preset 1: Hidden", color="#E8F5E9", hovercolor="#C8E6C9")
    btn2 = Button(ax_btn2, "Preset 2: Spotted", color="#FFEBEE", hovercolor="#FFCDD2")
    btn3 = Button(ax_btn3, "Preset 3: Outside Cone", color="#E3F2FD", hovercolor="#BBDEFB")

    for btn, text_color in ((btn1, "#1B5E20"), (btn2, "#B71C1C"), (btn3, "#0D47A1")):
        btn.label.set_fontsize(8.8)
        btn.label.set_fontweight("bold")
        btn.label.set_color(text_color)

    # Guard flag to prevent redundant redraws during batch preset/click updates
    state = {"updating": False}

    def update_simulation(_val=None):
        """Re-run all three Linear Algebra modules and refresh every visual."""
        if state["updating"]:
            return

        angle_deg = float(sl_angle.val)
        player_pos = np.array([float(sl_px.val), float(sl_py.val)])
        pillar_pos = np.array([float(sl_cx.val), float(sl_cy.val)])
        pillar_radius = float(sl_cr.val)

        results = run_detection_pipeline(angle_deg, player_pos, pillar_pos, pillar_radius)

        # Update Top Banner
        banner_text.set_text(f"STATUS: {results['verdict']}")
        banner_text.set_color(results["color"])
        ax_banner.set_facecolor(results["banner_bg"])
        for spine in ax_banner.spines.values():
            spine.set_edgecolor(results["color"])

        # Update Left 2D Map
        draw_map(ax_map, player_pos, pillar_pos, pillar_radius, results)

        # Update Right Linear Algebra Panel
        math_text.set_text(build_math_breakdown_text(results))
        math_verdict_text.set_text(f"FINAL VERDICT: {results['verdict']}")
        math_verdict_text.set_color(results["color"])

        fig.canvas.draw_idle()

    def apply_preset(preset_key):
        """Load one of the three built-in hand-calculation verification presets."""
        cfg = PRESETS[preset_key]
        state["updating"] = True
        try:
            sl_angle.set_val(cfg["angle_deg"])
            sl_px.set_val(cfg["player_x"])
            sl_py.set_val(cfg["player_y"])
            sl_cx.set_val(cfg["pillar_x"])
            sl_cy.set_val(cfg["pillar_y"])
            sl_cr.set_val(cfg["pillar_radius"])
        finally:
            state["updating"] = False
        update_simulation()

    def on_map_click(event):
        """Bonus convenience: left-click on the 2D map to move the Player."""
        if event.inaxes != ax_map or event.button != 1:
            return
        if event.xdata is None or event.ydata is None:
            return

        new_x = round(float(np.clip(event.xdata, -1.0, 7.0)), 1)
        new_y = round(float(np.clip(event.ydata, -1.0, 7.0)), 1)

        state["updating"] = True
        try:
            sl_px.set_val(new_x)
            sl_py.set_val(new_y)
        finally:
            state["updating"] = False
        update_simulation()

    # Connect slider, button, and mouse-click events
    for slider in (sl_angle, sl_px, sl_py, sl_cx, sl_cy, sl_cr):
        slider.on_changed(update_simulation)

    btn1.on_clicked(lambda _event: apply_preset("preset1"))
    btn2.on_clicked(lambda _event: apply_preset("preset2"))
    btn3.on_clicked(lambda _event: apply_preset("preset3"))
    fig.canvas.mpl_connect("button_press_event", on_map_click)

    # Render initial state (Preset 1)
    update_simulation()

    # Keep widget references alive so Matplotlib does not garbage-collect callbacks
    widgets = {
        "sliders": (sl_angle, sl_px, sl_py, sl_cx, sl_cy, sl_cr),
        "buttons": (btn1, btn2, btn3),
        "apply_preset": apply_preset,
        "update_simulation": update_simulation,
    }
    return fig, widgets


if __name__ == "__main__":
    _fig, _widgets = create_simulator()
    plt.show()
