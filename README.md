# Stealth Game Vision: Implemented Linear Algebra (ES205)

**Live Interactive Demo (Vercel):** https://stealth-game-vision.vercel.app  
**GitHub Repository:** https://github.com/riyan-developerr/stealth-game-vision-implemented-linear-algebr

An interactive 2D stealth-game detection simulator built for an undergraduate **Linear Algebra (ES205)** course project. It demonstrates how game engines combine **2D orthogonal rotation matrices**, **dot products & unit vectors**, and **orthogonal projection** to compute enemy line-of-sight visibility and cover occlusion in real time.

Available in both:
- **Interactive Web Edition** (`web/`) — instant 60 FPS browser app deployed on **Vercel** for classroom/projector demos.
- **Desktop Python Editions** (`stealth_vision_sim_v2.py` & `stealth_vision_sim.py`) — pure `NumPy` + `Matplotlib` standalone scripts.

---

## Core Linear Algebra Modules (3-Student Split)

Every update executes three standalone, clearly documented functions in sequence:

| Module | Owner | Linear Algebra Concept | Key Equations |
| :--- | :--- | :--- | :--- |
| **Module 1** | Student 1 | **2D Orthogonal Rotation Matrix (`SO(2)`)** | $R(\theta) = \begin{bmatrix}\cos\theta & -\sin\theta \\ \sin\theta & \cos\theta\end{bmatrix},\; f = R f_0,\; R^T R = I,\; \|f\| = 1$ |
| **Module 2** | Student 2 | **Dot Product & Unit Vectors (90° Vision Cone)** | $d = p_{\text{player}} - p_{\text{guard}},\; \hat{d} = \frac{d}{\|d\|},\; \|d\| \le 7.0,\; f \cdot \hat{d} \ge \cos(45^\circ) \approx 0.7071$ |
| **Module 3** | Student 3 | **Orthogonal Projection & Decomposition (Cover)** | $w = p_{\text{pillar}} - p_{\text{guard}},\; t = \frac{w \cdot d}{d \cdot d},\; \text{proj}_w = t d,\; z = w - \text{proj}_w$; blocks iff $0 < t < 1$ and $\|z\| \le r$ |

### Detection Priority
1. **Out of Range** ($\|d\| > 7.0$) → `SAFE (Out of Range)`
2. **Outside Vision Cone** ($f \cdot \hat{d} < \cos 45^\circ$) → `SAFE (Outside Vision Cone)`
3. **Blocked by Any Pillar** ($0 < t < 1$ and $\|z\| \le r$) → `HIDDEN (Blocked by P#)`
4. **Clear Line of Sight** → `SPOTTED!`

---

## Built-In Hand-Calculation Verification Presets

All three versions (`v1`, `v2`, and the live Web Edition) include one-click verification presets matching exact hand calculations (Guard at `(0, 0)`, Pillar `P1` at `(1, 2)`, `r = 1.2`, Vision Range `7.0`, FOV `90°`):

| Preset | Guard `θ` | Player | `d` & `‖d‖` | `f · d_hat` | `t`, `proj_w`, `z`, `‖z‖` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **Preset 1: Hidden** | `0°` | `(4, 3)` | `[4, 3]`, `5.0` | `0.800` (In Cone) | `t = 0.40`, `[1.6, 1.2]`, `[-0.6, 0.8]`, `‖z‖ = 1.00 <= 1.20` | **HIDDEN (Blocked by P1)** |
| **Preset 2: Spotted** | `0°` | `(5, 0)` | `[5, 0]`, `5.0` | `1.000` (In Cone) | `t = 0.20`, `[1.0, 0.0]`, `[0.0, 2.0]`, `‖z‖ = 2.00 > 1.20` | **SPOTTED!** |
| **Preset 3: Outside Cone** | `90°` | `(5, 0)` | `[5, 0]`, `5.0` | `0.000` (Outside) | `t = 0.20`, `[1.0, 0.0]`, `[0.0, 2.0]`, `‖z‖ = 2.00 > 1.20` | **SAFE (Outside Vision Cone)** |

---

## Interactive Features (`v2` & Web Edition)

- **Expanded `[-8, 8] × [-8, 8]` Room:** Guard centered at `(0, 0)` so the full radius-7 vision cone never clips.
- **4 Concept Focus Views:** `1 Rotation` (Indigo), `2 Vision Cone` (Burnt Orange), `3 Cover` (Purple), and `Show All`, each with a plain-English explanation sentence and computed `R^T R` matrix.
- **Direct Mouse / Touch Dragging:** Drag the Player, any Pillar (`1–3` pillars via `+ Add Pillar` / `- Remove Pillar`), or the white handle at the tip of `f` to aim.
- **Overlap Prevention:** Blocks placing or resizing any pillar over the Guard or Player (and prevents `+ Add Pillar` from overlapping existing pillars), displaying a clear warning banner.
- **Smooth Patrol Mode:** `Play Patrol / Pause Patrol` smoothly sweeps `±60°` around the current angle with clean `[0°, 360°)` wrapping (`0° - 60° = 300°`).

---

## Repository Structure

```text
.
├── stealth_vision_sim_v2.py   # Enhanced Python desktop GUI (NumPy + Matplotlib, blitted patrol)
├── stealth_vision_sim.py      # Original Python desktop GUI (v1 baseline)
├── web/                       # Live browser presentation app deployed on Vercel
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── tests/
│   └── test_simulator.py      # Automated unit tests for v1, v2, presets, overlap & assets
├── requirements.txt           # Python dependencies (numpy, matplotlib)
├── vercel.json                # Static Vercel config serving web/
└── README.md
```

---

## Quick Start (Local Desktop & Tests)

### 1. Install Python Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Enhanced Desktop Simulator (v2)
```bash
python stealth_vision_sim_v2.py
```

*(Original v1 baseline: `python stealth_vision_sim.py`)*

### 3. Run the Automated Test Suite
```bash
python -m unittest discover -s tests -v
```

### 4. Preview the Web Edition Locally
```bash
python -m http.server 8000 --directory web
```
Then open `http://localhost:8000` in your browser.

---

## Limitations
- **2D Planar Geometry Only:** Models a top-down 2D slice ($\mathbb{R}^2$); ignores 3D elevation, crouch height, and 3D rotations ($SO(3)$).
- **Point-Mass Player & Circular Obstacles:** Treats the player as a zero-radius point and cover strictly as circles (no polygonal walls or hitboxes).
- **Center-Projection Parameter Rule:** Cover uses $0 < t < 1$ on the pillar center combined with $\|z\| \le r$ rather than full quadratic ray-segment–circle intersection at the endpoints.
- **Static Snapshot Physics:** Focuses strictly on geometric visibility rather than full game loops, sound propagation, or pathfinding.
