/**
 * Stealth Game Enemy Vision & Cover Simulator — Interactive Web Edition
 * =====================================================================
 * Faithful 60 FPS HTML5 Canvas web port of stealth_vision_sim_v2.py (ES205).
 * Implements the exact same three standalone Linear Algebra modules:
 *   - Module 1 (Student 1): module1_rotate_guard(angleDeg)
 *   - Module 2 (Student 2): module2_check_vision_cone(...)
 *   - Module 3 (Student 3): module3_check_pillar_cover(...)
 */

"use strict";

// =============================================================================
// CONSTANTS, CONSISTENT CONCEPT COLOURS & VERIFICATION PRESETS
// =============================================================================

const GUARD_POS = [0.0, 0.0];
const MAP_MIN = -8.0;
const MAP_MAX = 8.0;
const VISION_RANGE = 7.0;
const FOV_DEG = 90.0;
const HALF_FOV_DEG = FOV_DEG / 2.0; // 45 deg -> cos(45 deg) ~= 0.7071
const EPS = 1e-9;
const OVERLAP_CLEARANCE = 0.15;
const MAX_PILLARS = 3;
const MIN_RADIUS = 0.3;
const MAX_RADIUS = 2.5;

const COLOR_ROT = "#1D4ED8";       // Module 1: Rotation (Indigo)
const COLOR_CONE = "#C2410C";      // Module 2: Vision Cone (Burnt Orange)
const COLOR_CONE_FILL = "#FED7AA";
const COLOR_COVER = "#7E22CE";     // Module 3: Cover / Projection (Purple)
const COLOR_COVER_BG = "#F3E8FF";
const COLOR_ALL = "#334155";       // Show All (Slate)

const COLOR_HIDDEN = "#15803D";    // Green
const COLOR_SPOTTED = "#B91C1C";   // Red
const COLOR_SPOTTED_CONE = "#FCA5A5";
const COLOR_OUTSIDE = "#0369A1";   // Blue
const COLOR_SAFE = "#334155";      // Slate

const PRESETS = {
  preset1: {
    name: "Preset 1: Hidden",
    angleDeg: 0.0,
    playerPos: [4.0, 3.0],
    pillarPos: [1.0, 2.0],
    pillarRadius: 1.2,
  },
  preset2: {
    name: "Preset 2: Spotted",
    angleDeg: 0.0,
    playerPos: [5.0, 0.0],
    pillarPos: [1.0, 2.0],
    pillarRadius: 1.2,
  },
  preset3: {
    name: "Preset 3: Outside Cone",
    angleDeg: 90.0,
    playerPos: [5.0, 0.0],
    pillarPos: [1.0, 2.0],
    pillarRadius: 1.2,
  },
};

const CONCEPT_EXPLANATIONS = {
  rotation:
    "A 2x2 orthogonal rotation matrix turns the guard's unit facing vector f_0 without stretching or distorting it.",
  cone:
    "The dot product of two unit vectors equals cos(angle), letting us test the 90° vision cone quickly.",
  cover:
    "Orthogonal projection splits pillar vector w into a part along the sight line (proj_w) and shortest offset z.",
  all:
    "All three modules run in order: Rotate Guard -> Test Vision Cone -> Project Pillar(s) for Cover.",
};

// =============================================================================
// BASIC VECTOR & FORMATTING HELPERS (EXPLICIT LINEAR ALGEBRA, NO HIDDEN MAGIC)
// =============================================================================

function vecSub(a, b) {
  return [a[0] - b[0], a[1] - b[1]];
}

function vecAdd(a, b) {
  return [a[0] + b[0], a[1] + b[1]];
}

function vecScale(v, s) {
  return [v[0] * s, v[1] * s];
}

function vecDot(a, b) {
  return a[0] * b[0] + a[1] * b[1];
}

function vecNorm(v) {
  return Math.hypot(v[0], v[1]);
}

function cleanZero(val) {
  return Math.abs(val) < EPS ? 0.0 : val;
}

function padNum(val, width, decimals) {
  const n = cleanZero(val);
  const str = n.toFixed(decimals);
  return str.padStart(width, " ");
}

function formatVec(v, decimals = 2) {
  const x = cleanZero(v[0]);
  const y = cleanZero(v[1]);
  const sx = (x >= 0 ? " " : "") + x.toFixed(decimals);
  const sy = (y >= 0 ? " " : "") + y.toFixed(decimals);
  return `[${sx}, ${sy}]`;
}

function wrapAngleDeg(angleDeg) {
  const wrapped = ((angleDeg % 360) + 360) % 360;
  return Math.abs(wrapped) < 1e-9 || Math.abs(wrapped - 360) < 1e-9 ? 0.0 : wrapped;
}

function clamp(v, lo, hi) {
  return Math.min(Math.max(v, lo), hi);
}

// =============================================================================
// STUDENT 1 — MODULE 1: 2D ORTHOGONAL ROTATION MATRIX
// =============================================================================

function module1_rotate_guard(angleDeg) {
  const f0 = [1.0, 0.0];
  const thetaRad = (angleDeg * Math.PI) / 180.0;
  const cosT = Math.cos(thetaRad);
  const sinT = Math.sin(thetaRad);

  // R = [[cos(theta), -sin(theta)], [sin(theta), cos(theta)]]
  const R = [
    [cosT, -sinT],
    [sinT, cosT],
  ];

  // f = R @ f_0
  const f = [
    R[0][0] * f0[0] + R[0][1] * f0[1],
    R[1][0] * f0[0] + R[1][1] * f0[1],
  ];

  // Explicitly compute R^T @ R to prove orthogonality (R^T R = I)
  const RTR = [
    [R[0][0] * R[0][0] + R[1][0] * R[1][0], R[0][0] * R[0][1] + R[1][0] * R[1][1]],
    [R[0][1] * R[0][0] + R[1][1] * R[1][0], R[0][1] * R[0][1] + R[1][1] * R[1][1]],
  ];

  const fNorm = vecNorm(f);
  const orthoError = Math.hypot(
    RTR[0][0] - 1.0,
    RTR[0][1],
    RTR[1][0],
    RTR[1][1] - 1.0
  );

  return { angleDeg, thetaRad, f0, R, f, RTR, fNorm, orthoError };
}

// =============================================================================
// STUDENT 2 — MODULE 2: DOT PRODUCT & UNIT VECTORS (VISION CONE)
// =============================================================================

function module2_check_vision_cone(
  guardPos,
  facingVec,
  playerPos,
  visionRange = VISION_RANGE,
  halfFovDeg = HALF_FOV_DEG
) {
  const d = vecSub(playerPos, guardPos);
  const dist = vecNorm(d);
  const cosThreshold = Math.cos((halfFovDeg * Math.PI) / 180.0);

  let dHat, dotVal, angleBetweenDeg, inRange, inCone;
  if (dist < EPS) {
    dHat = [0.0, 0.0];
    dotVal = 1.0;
    angleBetweenDeg = 0.0;
    inRange = true;
    inCone = true;
  } else {
    dHat = [d[0] / dist, d[1] / dist];
    dotVal = vecDot(facingVec, dHat);
    angleBetweenDeg = (Math.acos(clamp(dotVal, -1.0, 1.0)) * 180.0) / Math.PI;
    inRange = dist <= visionRange + EPS;
    inCone = dotVal >= cosThreshold - EPS;
  }

  return {
    d,
    dist,
    dHat,
    dotVal,
    cosThreshold,
    angleBetweenDeg,
    visionRange,
    halfFovDeg,
    inRange,
    inCone,
    inVision: inRange && inCone,
  };
}

// =============================================================================
// STUDENT 3 — MODULE 3: ORTHOGONAL PROJECTION & COVER
// =============================================================================

function module3_check_pillar_cover(guardPos, playerPos, pillarPos, pillarRadius) {
  const d = vecSub(playerPos, guardPos);
  const w = vecSub(pillarPos, guardPos);
  const dDotD = vecDot(d, d);

  let t, projW, z, perpDist, orthoDot, betweenGuardAndPlayer, withinRadius, isBlocked;
  if (dDotD < EPS) {
    t = 0.0;
    projW = [0.0, 0.0];
    z = [w[0], w[1]];
    perpDist = vecNorm(z);
    orthoDot = 0.0;
    betweenGuardAndPlayer = false;
    withinRadius = perpDist <= pillarRadius + EPS;
    isBlocked = false;
  } else {
    t = vecDot(w, d) / dDotD;
    projW = vecScale(d, t);
    z = vecSub(w, projW);
    perpDist = vecNorm(z);
    orthoDot = vecDot(projW, z);
    betweenGuardAndPlayer = t > 0.0 && t < 1.0;
    withinRadius = perpDist <= pillarRadius + EPS;
    isBlocked = betweenGuardAndPlayer && withinRadius;
  }

  let tLocation;
  if (dDotD < EPS) tLocation = "N/A (dist = 0)";
  else if (t <= 0.0) tLocation = "Behind Guard (t <= 0)";
  else if (t >= 1.0) tLocation = "Behind Player (t >= 1)";
  else tLocation = "Between Guard & Player";

  return {
    w,
    t,
    projW,
    projPoint: vecAdd(guardPos, projW),
    z,
    perpDist,
    pillarRadius,
    orthoDot,
    betweenGuardAndPlayer,
    withinRadius,
    isBlocked,
    tLocation,
  };
}

// =============================================================================
// OVERLAP PROTECTION & MULTI-PILLAR PIPELINE
// =============================================================================

function pillarOverlapsActor(pillarPos, pillarRadius, guardPos, playerPos) {
  if (vecNorm(vecSub(pillarPos, guardPos)) <= pillarRadius + OVERLAP_CLEARANCE) {
    return { overlaps: true, who: "Guard" };
  }
  if (vecNorm(vecSub(pillarPos, playerPos)) <= pillarRadius + OVERLAP_CLEARANCE) {
    return { overlaps: true, who: "Player" };
  }
  return { overlaps: false, who: "" };
}

function playerInsideAnyPillar(playerPos, pillars) {
  for (let i = 0; i < pillars.length; i++) {
    if (vecNorm(vecSub(playerPos, pillars[i].pos)) <= pillars[i].radius + OVERLAP_CLEARANCE) {
      return i + 1;
    }
  }
  return null;
}

function findSafeNewPillarPos(guardPos, playerPos, pillars, newRadius = 1.0) {
  const preferred = [
    [-3.0, 2.0],
    [2.0, -3.0],
    [-3.0, -3.0],
    [3.5, 4.5],
    [-4.0, 4.0],
    [4.5, -3.5],
    [-5.0, 0.0],
    [0.0, 5.0],
    [0.0, -5.0],
  ];
  const grid = [];
  for (let gx = -6.0; gx <= 6.0; gx += 1.5) {
    for (let gy = -6.0; gy <= 6.0; gy += 1.5) {
      grid.push([gx, gy]);
    }
  }

  for (const cand of preferred.concat(grid)) {
    const ov = pillarOverlapsActor(cand, newRadius, guardPos, playerPos);
    if (ov.overlaps) continue;
    const hitsOther = pillars.some(
      (p) => vecNorm(vecSub(cand, p.pos)) <= newRadius + p.radius + OVERLAP_CLEARANCE
    );
    if (!hitsOther) return [cand[0], cand[1]];
  }
  return null;
}

function runDetectionPipeline(angleDeg, playerPos, pillars) {
  const m1 = module1_rotate_guard(angleDeg);
  const m2 = module2_check_vision_cone(GUARD_POS, m1.f, playerPos, VISION_RANGE, HALF_FOV_DEG);
  const m3List = pillars.map((p) =>
    module3_check_pillar_cover(GUARD_POS, playerPos, p.pos, p.radius)
  );
  const blockingIndices = m3List
    .map((res, idx) => (res.isBlocked ? idx : -1))
    .filter((idx) => idx >= 0);
  const anyBlocked = blockingIndices.length > 0;
  const blockingNames = blockingIndices.map((i) => `P${i + 1}`).join(", ");

  let verdict, shortVerdict, statusClass, color, coneFill;
  if (!m2.inRange) {
    verdict = "SAFE (Out of Range)";
    shortVerdict = "SAFE (OUT OF RANGE)";
    statusClass = "status-safe";
    color = COLOR_SAFE;
    coneFill = COLOR_CONE_FILL;
  } else if (!m2.inCone) {
    verdict = "SAFE (Outside Vision Cone)";
    shortVerdict = "SAFE (OUTSIDE CONE)";
    statusClass = "status-outside";
    color = COLOR_OUTSIDE;
    coneFill = COLOR_CONE_FILL;
  } else if (anyBlocked) {
    verdict = `HIDDEN (Blocked by ${blockingNames})`;
    shortVerdict = "HIDDEN";
    statusClass = "status-hidden";
    color = COLOR_HIDDEN;
    coneFill = COLOR_CONE_FILL;
  } else {
    verdict = "SPOTTED!";
    shortVerdict = "SPOTTED!";
    statusClass = "status-spotted";
    color = COLOR_SPOTTED;
    coneFill = COLOR_SPOTTED_CONE;
  }

  const rangeYN = m2.inRange ? "YES" : "NO";
  const coneYN = m2.inCone ? "YES" : "NO";
  const blockedStr = anyBlocked ? `YES (${blockingNames})` : "NO";
  const checklistText = `In range: ${rangeYN}   |   In cone: ${coneYN}   |   Blocked: ${blockedStr}   ->   ${shortVerdict}`;

  return {
    m1,
    m2,
    m3List,
    blockingIndices,
    blockingNames,
    anyBlocked,
    verdict,
    shortVerdict,
    statusClass,
    checklistText,
    color,
    coneFill,
  };
}

function buildPanelContent(results, viewMode, selectedIdx) {
  const { m1, m2 } = results;
  const m3 = results.m3List[selectedIdx];
  const selName = `P${selectedIdx + 1}`;

  const rangeCmp = m2.inRange ? "<=" : ">";
  const rangeFlag = m2.inRange ? "IN RANGE" : "OUT OF RANGE";
  const coneCmp = m2.inCone ? ">=" : "<";
  const coneFlag = m2.inCone ? "IN CONE" : "OUTSIDE CONE";
  const distCmp = m3.withinRadius ? "<=" : ">";
  const selBlockFlag = m3.isBlocked ? "BLOCKS SIGHT" : "CLEAR";

  let overallCover;
  if (results.anyBlocked) {
    overallCover = m3.isBlocked
      ? `BLOCKED by ${results.blockingNames}`
      : `BLOCKED by ${results.blockingNames}  (${selName} is clear)`;
  } else {
    overallCover = "NOT BLOCKED (all pillars clear)";
  }

  let title, accent, body;
  if (viewMode === "rotation") {
    title = "1. Rotation Matrix  (Student 1)";
    accent = COLOR_ROT;
    body = [
      `Angle:  theta = ${padNum(m1.angleDeg, 5, 1)}°  (${m1.thetaRad.toFixed(3)} rad)`,
      `Base:   f_0   = [ 1.00,  0.00]`,
      ``,
      `R     = [ ${padNum(m1.R[0][0], 6, 3)}  ${padNum(m1.R[0][1], 6, 3)} ]`,
      `        [ ${padNum(m1.R[1][0], 6, 3)}  ${padNum(m1.R[1][1], 6, 3)} ]`,
      ``,
      `f     = R @ f_0 = ${formatVec(m1.f, 3)}`,
      `||f|| = ${m1.fNorm.toFixed(3)}  (pure rotation, no stretch)`,
      ``,
      `R^T R = [ ${padNum(m1.RTR[0][0], 6, 3)}  ${padNum(m1.RTR[0][1], 6, 3)} ]  (computed)`,
      `        [ ${padNum(m1.RTR[1][0], 6, 3)}  ${padNum(m1.RTR[1][1], 6, 3)} ]  err = ${m1.orthoError.toExponential(1)}`,
    ].join("\n");
  } else if (viewMode === "cone") {
    title = "2. Vision Cone & Dot Product  (Student 2)";
    accent = COLOR_CONE;
    body = [
      `Guard -> Player:  d = ${formatVec(m2.d)}`,
      `Distance:     ||d|| = ${padNum(m2.dist, 5, 2)} ${rangeCmp} ${m2.visionRange.toFixed(1)}`,
      `Range check:          -> ${rangeFlag}`,
      ``,
      `Unit vector:  d_hat = d / ||d||`,
      `                    = ${formatVec(m2.dHat, 3)}`,
      `Guard aim:    f     = ${formatVec(m1.f, 3)}`,
      ``,
      `Dot product:  f · d_hat = ${padNum(m2.dotVal, 6, 3)}`,
      `Threshold:    cos(45°)  = ${padNum(m2.cosThreshold, 6, 3)}`,
      `Cone check:   ${padNum(m2.dotVal, 6, 3)} ${coneCmp} 0.707  -> ${coneFlag}`,
      `Angle(f, d):  ${padNum(m2.angleBetweenDeg, 5, 1)}°  (half-FOV = 45°)`,
    ].join("\n");
  } else if (viewMode === "cover") {
    title = `3. Orthogonal Projection & Cover — ${selName}  (Student 3)`;
    accent = COLOR_COVER;
    body = [
      `Inspecting:  ${selName}  (radius r = ${m3.pillarRadius.toFixed(1)})`,
      `w      = pillar - guard  = ${formatVec(m3.w)}`,
      `t      = (w · d)/(d · d) = ${padNum(m3.t, 6, 3)}`,
      `         -> ${m3.tLocation}`,
      `proj_w = t * d           = ${formatVec(m3.projW)}`,
      `z      = w - proj_w      = ${formatVec(m3.z)}`,
      `Check:   proj_w · z      = ${cleanZero(m3.orthoDot).toFixed(2)}  (z perp d)`,
      `||z||  = ${padNum(m3.perpDist, 5, 2)} ${distCmp} ${m3.pillarRadius.toFixed(2)} (r)  -> ${selBlockFlag}`,
      ``,
      `All Pillars (${results.m3List.length}): ${overallCover}`,
    ].join("\n");
  } else {
    title = "All Modules Summary";
    accent = COLOR_ALL;
    body = [
      `[1] ROTATION  theta = ${padNum(m1.angleDeg, 5, 1)}°,  f = ${formatVec(m1.f, 2)}`,
      `    R = [${padNum(m1.R[0][0], 5, 2)} ${padNum(m1.R[0][1], 5, 2)}]   R^T R = [${padNum(m1.RTR[0][0], 5, 2)} ${padNum(m1.RTR[0][1], 5, 2)}]`,
      `        [${padNum(m1.R[1][0], 5, 2)} ${padNum(m1.R[1][1], 5, 2)}]           [${padNum(m1.RTR[1][0], 5, 2)} ${padNum(m1.RTR[1][1], 5, 2)}]`,
      ``,
      `[2] CONE  d = ${formatVec(m2.d)}, ||d|| = ${m2.dist.toFixed(2)} (${rangeFlag})`,
      `    d_hat = ${formatVec(m2.dHat, 2)}, f·d_hat = ${m2.dotVal.toFixed(3)} (${coneFlag})`,
      ``,
      `[3] COVER (${selName}, r = ${m3.pillarRadius.toFixed(1)})  t = ${m3.t.toFixed(3)}`,
      `    proj_w = ${formatVec(m3.projW)},  z = ${formatVec(m3.z)}`,
      `    ||z|| = ${m3.perpDist.toFixed(2)} ${distCmp} ${m3.pillarRadius.toFixed(2)} -> ${selBlockFlag}`,
      `    Overall: ${overallCover}`,
    ].join("\n");
  }

  return { title, accent, explanation: CONCEPT_EXPLANATIONS[viewMode], body };
}

// =============================================================================
// APPLICATION CONTROLLER & 60 FPS CANVAS RENDERER
// =============================================================================

if (typeof document !== "undefined") {
  const canvas = document.getElementById("stealth-canvas");
  const ctx = canvas.getContext("2d");

  const elBanner = document.getElementById("status-banner");
  const elBannerText = document.getElementById("banner-text");
  const elChecklist = document.getElementById("checklist-bar");
  const elNotice = document.getElementById("notice-bar");
  const elMathCard = document.getElementById("math-card");
  const elPanelTitle = document.getElementById("panel-title");
  const elPanelExplain = document.getElementById("panel-explain");
  const elPanelMath = document.getElementById("panel-math");
  const elSliderAngle = document.getElementById("slider-angle");
  const elValAngle = document.getElementById("val-angle");
  const elLabelRadius = document.getElementById("label-radius");
  const elSliderRadius = document.getElementById("slider-radius");
  const elValRadius = document.getElementById("val-radius");
  const elBtnPatrol = document.getElementById("btn-patrol");
  const elBtnAdd = document.getElementById("btn-add-pillar");
  const elBtnRemove = document.getElementById("btn-remove-pillar");
  const elPillarStatus = document.getElementById("pillar-status");
  const viewButtons = Array.from(document.querySelectorAll(".view-btn"));

  const state = {
    angleDeg: PRESETS.preset1.angleDeg,
    playerPos: [...PRESETS.preset1.playerPos],
    pillars: [{ pos: [...PRESETS.preset1.pillarPos], radius: PRESETS.preset1.pillarRadius }],
    selectedPillar: 0,
    viewMode: "all",
    dragTarget: null,
    patrolActive: false,
    patrolCenter: 0.0,
    patrolStartMs: 0,
    patrolRafId: null,
    lastResults: null,
  };

  // Layout metrics for coordinate <-> pixel conversion on the square canvas
  const PAD = { left: 42, right: 16, top: 16, bottom: 38 };
  let plotSize = 400;

  function resizeCanvas() {
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(300, Math.round(rect.width));
    const h = Math.max(300, Math.round(rect.height));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    plotSize = Math.min(w - PAD.left - PAD.right, h - PAD.top - PAD.bottom);
  }

  function worldToPx(wx, wy) {
    const scale = plotSize / (MAP_MAX - MAP_MIN);
    return [
      PAD.left + (wx - MAP_MIN) * scale,
      PAD.top + (MAP_MAX - wy) * scale,
    ];
  }

  function pxToWorld(px, py) {
    const scale = plotSize / (MAP_MAX - MAP_MIN);
    return [
      MAP_MIN + (px - PAD.left) / scale,
      MAP_MAX - (py - PAD.top) / scale,
    ];
  }

  function worldLenToPx(len) {
    return (len * plotSize) / (MAP_MAX - MAP_MIN);
  }

  function drawPillLabel(text, wx, wy, textColor, borderColor = null, italic = false, alpha = 1.0) {
    const cx = clamp(wx, -6.4, 6.4);
    const cy = clamp(wy, -7.2, 7.2);
    const [px, py] = worldToPx(cx, cy);
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.font = `${italic ? "italic " : ""}700 13px "Segoe UI", system-ui, sans-serif`;
    const metrics = ctx.measureText(text);
    const padX = 6;
    const boxW = metrics.width + padX * 2;
    const boxH = 21;
    const x0 = px - boxW / 2;
    const y0 = py - boxH / 2;

    ctx.fillStyle = "rgba(255, 255, 255, 0.92)";
    ctx.beginPath();
    ctx.roundRect(x0, y0, boxW, boxH, 4);
    ctx.fill();

    if (borderColor) {
      ctx.strokeStyle = borderColor;
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }

    ctx.fillStyle = textColor;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(text, px, py + 0.5);
    ctx.restore();
  }

  function drawArrow(fromW, toW, color, lineWidth = 3, alpha = 1.0) {
    const [x1, y1] = worldToPx(fromW[0], fromW[1]);
    const [x2, y2] = worldToPx(toW[0], toW[1]);
    const ang = Math.atan2(y2 - y1, x2 - x1);
    const headLen = 10;

    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = lineWidth;
    ctx.lineCap = "round";

    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2 - Math.cos(ang) * 4, y2 - Math.sin(ang) * 4);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - headLen * Math.cos(ang - Math.PI / 6), y2 - headLen * Math.sin(ang - Math.PI / 6));
    ctx.lineTo(x2 - headLen * Math.cos(ang + Math.PI / 6), y2 - headLen * Math.sin(ang + Math.PI / 6));
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function drawCanvas(results) {
    resizeCanvas();
    const w = canvas.getBoundingClientRect().width;
    const h = canvas.getBoundingClientRect().height;
    ctx.clearRect(0, 0, w, h);

    const { m1, m2, m3List } = results;
    const mode = state.viewMode;
    const selIdx = state.selectedPillar;
    const pillars = state.pillars;
    const playerPos = state.playerPos;

    // 1. Grid & Coordinate Axes
    ctx.save();
    ctx.font = '600 12px "Segoe UI", system-ui, sans-serif';
    for (let v = MAP_MIN; v <= MAP_MAX; v += 2) {
      const [gx] = worldToPx(v, 0);
      const [, gy] = worldToPx(0, v);

      // Vertical grid line
      ctx.strokeStyle = v === 0 ? "#94A3B8" : "#E2E8F0";
      ctx.lineWidth = v === 0 ? 1.3 : 1;
      ctx.setLineDash(v === 0 ? [] : [4, 4]);
      ctx.beginPath();
      ctx.moveTo(gx, PAD.top);
      ctx.lineTo(gx, PAD.top + plotSize);
      ctx.stroke();

      // Horizontal grid line
      ctx.beginPath();
      ctx.moveTo(PAD.left, gy);
      ctx.lineTo(PAD.left + plotSize, gy);
      ctx.stroke();

      // Tick labels
      ctx.setLineDash([]);
      ctx.fillStyle = "#334155";
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(String(v), gx, PAD.top + plotSize + 6);

      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(String(v), PAD.left - 8, gy);
    }

    // Axis titles
    ctx.fillStyle = "#0F172A";
    ctx.font = '700 13px "Segoe UI", system-ui, sans-serif';
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText("X", PAD.left + plotSize / 2, PAD.top + plotSize + 36);
    ctx.save();
    ctx.translate(14, PAD.top + plotSize / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.fillText("Y", 0, 0);
    ctx.restore();

    // Plot frame border
    ctx.strokeStyle = "#475569";
    ctx.lineWidth = 1.2;
    ctx.strokeRect(PAD.left, PAD.top, plotSize, plotSize);
    ctx.restore();

    // Clip geometry inside plot region
    ctx.save();
    ctx.beginPath();
    ctx.rect(PAD.left, PAD.top, plotSize, plotSize);
    ctx.clip();

    const [ox, oy] = worldToPx(0, 0);
    const rangePx = worldLenToPx(VISION_RANGE);

    // 2. Module 2: Range Circle & 90-degree Vision Cone Wedge
    if (mode === "cone") {
      ctx.save();
      ctx.strokeStyle = COLOR_CONE;
      ctx.globalAlpha = 0.5;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.arc(ox, oy, rangePx, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }

    const startRad = -((m1.angleDeg + HALF_FOV_DEG) * Math.PI) / 180.0;
    const endRad = -((m1.angleDeg - HALF_FOV_DEG) * Math.PI) / 180.0;
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(ox, oy);
    ctx.arc(ox, oy, rangePx, startRad, endRad);
    ctx.closePath();

    if (mode === "cone" || mode === "all") {
      ctx.fillStyle = results.coneFill;
      ctx.globalAlpha = mode === "cone" ? 0.42 : 0.32;
      ctx.fill();
      ctx.globalAlpha = 0.9;
      ctx.strokeStyle = results.verdict === "SPOTTED!" ? COLOR_SPOTTED : COLOR_CONE;
      ctx.lineWidth = 1.8;
      ctx.stroke();
    } else if (mode === "cover") {
      ctx.fillStyle = "#E2E8F0";
      ctx.globalAlpha = 0.25;
      ctx.fill();
      ctx.strokeStyle = "#94A3B8";
      ctx.lineWidth = 1.2;
      ctx.stroke();
    } else {
      ctx.fillStyle = "#DBEAFE";
      ctx.globalAlpha = 0.18;
      ctx.fill();
      ctx.strokeStyle = COLOR_ROT;
      ctx.globalAlpha = 0.35;
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }
    ctx.restore();

    // 3. Module 1: Aim guide ray, f_0 reference & angle arc
    if (mode === "rotation" || mode === "cone" || mode === "all") {
      const [gx, gy] = worldToPx(VISION_RANGE * m1.f[0], VISION_RANGE * m1.f[1]);
      ctx.save();
      ctx.strokeStyle = COLOR_ROT;
      ctx.globalAlpha = 0.35;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 4]);
      ctx.beginPath();
      ctx.moveTo(ox, oy);
      ctx.lineTo(gx, gy);
      ctx.stroke();
      ctx.restore();
    }

    if (mode === "rotation") {
      const [f0x, f0y] = worldToPx(2.2, 0);
      ctx.save();
      ctx.strokeStyle = COLOR_ROT;
      ctx.globalAlpha = 0.7;
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(ox, oy);
      ctx.lineTo(f0x, f0y);
      ctx.stroke();
      ctx.restore();
      drawPillLabel("f_0", 2.5, -0.65, COLOR_ROT);

      if (m1.angleDeg > 1.0) {
        const arcR = worldLenToPx(2.0);
        ctx.save();
        ctx.strokeStyle = COLOR_ROT;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(ox, oy, arcR, 0, -m1.thetaRad, true);
        ctx.stroke();
        ctx.restore();
        const mid = m1.thetaRad / 2;
        drawPillLabel(`${Math.round(m1.angleDeg)}°`, 2.75 * Math.cos(mid), 2.75 * Math.sin(mid), COLOR_ROT);
      }
    }

    // 4. Module 3: Pillars (circles)
    const dimPillars = mode === "rotation" || mode === "cone";
    pillars.forEach((pillar, idx) => {
      const [px, py] = worldToPx(pillar.pos[0], pillar.pos[1]);
      const rPx = worldLenToPx(pillar.radius);
      const isSel = idx === selIdx;
      const isBlk = m3List[idx].isBlocked;

      ctx.save();
      ctx.beginPath();
      ctx.arc(px, py, rPx, 0, Math.PI * 2);
      if (dimPillars) {
        ctx.fillStyle = "#E2E8F0";
        ctx.globalAlpha = 0.35;
        ctx.fill();
        ctx.globalAlpha = 0.55;
        ctx.strokeStyle = "#94A3B8";
        ctx.lineWidth = 1.4;
        ctx.stroke();
      } else if (isBlk) {
        ctx.fillStyle = "#BBF7D0";
        ctx.globalAlpha = 0.72;
        ctx.fill();
        ctx.globalAlpha = 1.0;
        ctx.strokeStyle = isSel ? COLOR_COVER : COLOR_HIDDEN;
        ctx.lineWidth = isSel ? 3.2 : 2.5;
        ctx.stroke();
      } else if (isSel) {
        ctx.fillStyle = COLOR_COVER_BG;
        ctx.globalAlpha = 0.72;
        ctx.fill();
        ctx.globalAlpha = 1.0;
        ctx.strokeStyle = COLOR_COVER;
        ctx.lineWidth = 3.0;
        ctx.stroke();
      } else {
        ctx.fillStyle = "#E2E8F0";
        ctx.globalAlpha = 0.55;
        ctx.fill();
        ctx.globalAlpha = 0.9;
        ctx.strokeStyle = "#64748B";
        ctx.lineWidth = 1.8;
        ctx.stroke();
      }

      // Center dot
      ctx.beginPath();
      ctx.arc(px, py, 3.8, 0, Math.PI * 2);
      ctx.fillStyle = dimPillars ? "#94A3B8" : isSel ? COLOR_COVER : isBlk ? COLOR_HIDDEN : "#475569";
      ctx.globalAlpha = dimPillars ? 0.5 : 1.0;
      ctx.fill();
      ctx.restore();
    });

    // 5. Module 2: Line of Sight d & Unit Vector d_hat
    if (mode === "cone" || mode === "cover" || mode === "all") {
      const [px, py] = worldToPx(playerPos[0], playerPos[1]);
      ctx.save();
      ctx.strokeStyle = mode === "cone" ? COLOR_CONE : results.color;
      ctx.lineWidth = 2.4;
      ctx.setLineDash([7, 5]);
      ctx.beginPath();
      ctx.moveTo(ox, oy);
      ctx.lineTo(px, py);
      ctx.stroke();
      ctx.restore();

      if (m2.dist > 2.2) {
        const dAnchor = vecScale(playerPos, 0.64);
        const dPerp = [m2.dHat[1], -m2.dHat[0]];
        drawPillLabel(
          "d",
          dAnchor[0] + 0.65 * dPerp[0],
          dAnchor[1] + 0.65 * dPerp[1],
          mode === "cone" ? COLOR_CONE : results.color,
          null,
          true
        );
      }
    }

    if (mode === "cone" && m2.dist >= EPS) {
      drawArrow(GUARD_POS, m2.dHat, COLOR_CONE, 2.8, 1.0);
      const dhPerp = [-m2.dHat[1], m2.dHat[0]];
      const dhSide = vecDot(dhPerp, m1.f) < 0 ? 1.0 : -1.0;
      drawPillLabel(
        "d_hat",
        1.45 * m2.dHat[0] + dhSide * 0.85 * dhPerp[0],
        1.45 * m2.dHat[1] + dhSide * 0.85 * dhPerp[1],
        COLOR_CONE
      );
    }

    // Compute smart Player label position first so ||z|| can avoid it
    const pOffsetX = playerPos[0] < 5.0 ? 0.45 : -0.45;
    const candAbove = [playerPos[0] + pOffsetX, playerPos[1] + 1.15];
    const candBelow = [playerPos[0] + pOffsetX, playerPos[1] - 1.15];
    let pLabelPos;
    if (playerPos[1] >= 6.2) pLabelPos = candBelow;
    else if (playerPos[1] <= -6.2) pLabelPos = candAbove;
    else {
      const minA = Math.min(...pillars.map((p) => vecNorm(vecSub(candAbove, p.pos)) - p.radius));
      const minB = Math.min(...pillars.map((p) => vecNorm(vecSub(candBelow, p.pos)) - p.radius));
      pLabelPos = minA >= minB - 0.15 ? candAbove : candBelow;
    }

    // 6. Module 3: Orthogonal Projection Geometry (selected pillar + any blocking pillar)
    pillars.forEach((pillar, idx) => {
      const m3 = m3List[idx];
      const isSel = idx === selIdx;
      const isBlk = m3.isBlocked;

      // Pillar label placement
      let outward;
      if (m3.perpDist > EPS) {
        outward = vecScale(m3.z, 1 / m3.perpDist);
      } else {
        const dPerp = m2.dist >= EPS ? [-m2.dHat[1], m2.dHat[0]] : [0, 1];
        const others = pillars.filter((_, j) => j !== idx).map((p) => p.pos);
        if (others.length > 0) {
          const cPos = vecAdd(pillar.pos, vecScale(dPerp, pillar.radius + 0.9));
          const cNeg = vecSub(pillar.pos, vecScale(dPerp, pillar.radius + 0.9));
          const dPos = Math.min(...others.map((op) => vecNorm(vecSub(cPos, op))));
          const dNeg = Math.min(...others.map((op) => vecNorm(vecSub(cNeg, op))));
          outward = dPos >= dNeg ? dPerp : vecScale(dPerp, -1);
        } else {
          outward = dPerp;
        }
      }
      const pLblX = pillar.pos[0] + outward[0] * (pillar.radius + 0.88);
      const pLblY = pillar.pos[1] + outward[1] * (pillar.radius + 0.88);
      let tag = `P${idx + 1}` + (isSel && pillars.length > 1 ? "*" : "");
      tag += isBlk && !dimPillars && !isSel ? " BLOCKING" : ` (r=${pillar.radius.toFixed(1)})`;
      const edgeC = dimPillars ? "#64748B" : isSel ? COLOR_COVER : isBlk ? COLOR_HIDDEN : "#475569";
      drawPillLabel(tag, pLblX, pLblY, edgeC, dimPillars ? "#CBD5E1" : edgeC, false, dimPillars ? 0.5 : 1.0);

      const showProj = (mode === "cover" || mode === "all") && m2.dist >= EPS && (isSel || isBlk);
      if (!showProj) return;

      const projPt = m3.projPoint;
      const projCol = isSel ? COLOR_COVER : COLOR_HIDDEN;
      const [ppx, ppy] = worldToPx(projPt[0], projPt[1]);
      const [cx, cy] = worldToPx(pillar.pos[0], pillar.pos[1]);

      // Vector w (Cover view, selected pillar)
      if (mode === "cover" && isSel) {
        ctx.save();
        ctx.strokeStyle = COLOR_COVER;
        ctx.lineWidth = 2;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(ox, oy);
        ctx.lineTo(cx, cy);
        ctx.stroke();
        ctx.restore();
        const wNorm = vecNorm(pillar.pos);
        if (wNorm > EPS) {
          const wPerp = [-pillar.pos[1] / wNorm, pillar.pos[0] / wNorm];
          drawPillLabel("w", 0.5 * pillar.pos[0] + 0.65 * wPerp[0], 0.5 * pillar.pos[1] + 0.65 * wPerp[1], COLOR_COVER, null, true);
        }
      }

      // Dotted sight-line extension when t < 0 or t > 1
      if (m3.t < 0 || m3.t > 1) {
        const anchor = m3.t < 0 ? GUARD_POS : playerPos;
        const [ax, ay] = worldToPx(anchor[0], anchor[1]);
        ctx.save();
        ctx.strokeStyle = "#64748B";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(ax, ay);
        ctx.lineTo(ppx, ppy);
        ctx.stroke();
        ctx.restore();
      }

      // Perpendicular vector z
      ctx.save();
      ctx.strokeStyle = projCol;
      ctx.lineWidth = 3.0;
      ctx.beginPath();
      ctx.moveTo(ppx, ppy);
      ctx.lineTo(cx, cy);
      ctx.stroke();
      ctx.restore();

      // Right-angle marker at proj_w
      if (m3.perpDist > 0.45) {
        const sq = Math.min(0.48, m3.perpDist * 0.35, m2.dist * 0.25);
        const zU = vecScale(m3.z, 1 / m3.perpDist);
        const along = m3.t > 0.1 ? vecScale(m2.dHat, -1) : m2.dHat;
        const c1 = vecAdd(projPt, vecScale(along, sq));
        const c2 = vecAdd(c1, vecScale(zU, sq));
        const c3 = vecAdd(projPt, vecScale(zU, sq));
        const [x1, y1] = worldToPx(c1[0], c1[1]);
        const [x2, y2] = worldToPx(c2[0], c2[1]);
        const [x3, y3] = worldToPx(c3[0], c3[1]);
        ctx.save();
        ctx.strokeStyle = projCol;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.lineTo(x3, y3);
        ctx.stroke();
        ctx.restore();
      }

      // Projected point diamond
      ctx.save();
      ctx.translate(ppx, ppy);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = projCol;
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 1.4;
      ctx.fillRect(-5, -5, 10, 10);
      ctx.strokeRect(-5, -5, 10, 10);
      ctx.restore();

      // Labels for selected pillar
      if (isSel && projPt[0] >= MAP_MIN + 0.3 && projPt[0] <= MAP_MAX - 0.3 && projPt[1] >= MAP_MIN + 0.3 && projPt[1] <= MAP_MAX - 0.3) {
        const zU = m3.perpDist > EPS ? vecScale(m3.z, 1 / m3.perpDist) : [0, 1];
        const guardLbl = m1.f[0] < -0.25 && m1.f[1] < -0.25 ? [-1.6, 1.2] : [-1.6, -1.25];
        let prx = projPt[0] - 1.0 * zU[0];
        let pry = projPt[1] - 1.0 * zU[1];
        if (Math.abs(prx - guardLbl[0]) < 1.9 && Math.abs(pry - guardLbl[1]) < 1.1) {
          pry -= 1.05;
        }
        drawPillLabel("proj_w", prx, pry, COLOR_COVER);

        const zMid = vecAdd(vecScale(vecAdd(projPt, pillar.pos), 0.5), vecScale(zU, 0.35));
        const candPos = vecAdd(zMid, vecScale(m2.dHat, 1.25));
        const candNeg = vecSub(zMid, vecScale(m2.dHat, 1.45));
        const avoidPts = [pLabelPos, [prx, pry]].concat(
          pillars.filter((_, j) => j !== idx).map((p) => p.pos)
        );
        const sPos = Math.min(...avoidPts.map((pt) => vecNorm(vecSub(candPos, pt))));
        const sNeg = Math.min(...avoidPts.map((pt) => vecNorm(vecSub(candNeg, pt))));
        const zChoice = sPos >= sNeg ? candPos : candNeg;
        drawPillLabel(`||z||=${m3.perpDist.toFixed(2)}`, zChoice[0], zChoice[1], COLOR_COVER, COLOR_COVER);
      }
    });

    // 7. Module 1: Guard facing unit vector f & draggable handle tip
    const rotAlpha = mode === "rotation" || mode === "all" ? 1.0 : 0.35;
    drawArrow(GUARD_POS, m1.f, COLOR_ROT, 3.2, rotAlpha);
    const [tipX, tipY] = worldToPx(m1.f[0], m1.f[1]);
    ctx.save();
    ctx.globalAlpha = rotAlpha;
    ctx.beginPath();
    ctx.arc(tipX, tipY, 5.5, 0, Math.PI * 2);
    ctx.fillStyle = "#FFFFFF";
    ctx.fill();
    ctx.strokeStyle = COLOR_ROT;
    ctx.lineWidth = 2.4;
    ctx.stroke();
    ctx.restore();

    if (mode === "rotation" || mode === "cone" || mode === "all") {
      const fPerp = [-m1.f[1], m1.f[0]];
      const side =
        mode === "rotation"
          ? m1.angleDeg > 0 && m1.angleDeg < 180 ? 1.0 : -1.0
          : vecDot(fPerp, m2.d) > EPS ? -1.0 : 1.0;
      drawPillLabel(
        "f",
        1.15 * m1.f[0] + side * 0.78 * fPerp[0],
        1.15 * m1.f[1] + side * 0.78 * fPerp[1],
        COLOR_ROT,
        null,
        true
      );
    }

    // 8. Guard Marker & Label
    ctx.save();
    ctx.beginPath();
    ctx.arc(ox, oy, 7.5, 0, Math.PI * 2);
    ctx.fillStyle = COLOR_ROT;
    ctx.fill();
    ctx.strokeStyle = "#FFFFFF";
    ctx.lineWidth = 2.0;
    ctx.stroke();
    ctx.restore();

    const gLblPos = m1.f[0] < -0.25 && m1.f[1] < -0.25 ? [-1.6, 1.2] : [-1.6, -1.25];
    drawPillLabel("Guard", gLblPos[0], gLblPos[1], COLOR_ROT, COLOR_ROT);

    // 9. Player Marker & Label
    const [plx, ply] = worldToPx(playerPos[0], playerPos[1]);
    const pColor = mode === "cone" ? COLOR_CONE : results.color;
    const pAlpha = mode === "rotation" ? 0.4 : 1.0;
    ctx.save();
    ctx.globalAlpha = pAlpha;
    ctx.fillStyle = pColor;
    ctx.strokeStyle = "#FFFFFF";
    ctx.lineWidth = 2.0;
    ctx.fillRect(plx - 7, ply - 7, 14, 14);
    ctx.strokeRect(plx - 7, ply - 7, 14, 14);
    ctx.restore();
    drawPillLabel(
      `Player (${cleanZero(playerPos[0]).toFixed(1)}, ${cleanZero(playerPos[1]).toFixed(1)})`,
      pLabelPos[0],
      pLabelPos[1],
      pColor,
      pColor,
      false,
      pAlpha
    );

    ctx.restore();
  }

  function setNotice(msg, isWarning = false) {
    elNotice.textContent = msg;
    elNotice.classList.toggle("warning", isWarning);
  }

  function stopPatrol() {
    if (!state.patrolActive) return;
    state.patrolActive = false;
    if (state.patrolRafId !== null) {
      cancelAnimationFrame(state.patrolRafId);
      state.patrolRafId = null;
    }
    elBtnPatrol.textContent = "Play Patrol";
    elBtnPatrol.classList.remove("running");
  }

  function renderAll() {
    state.angleDeg = wrapAngleDeg(state.angleDeg);
    state.selectedPillar = Math.min(state.selectedPillar, state.pillars.length - 1);

    const results = runDetectionPipeline(state.angleDeg, state.playerPos, state.pillars);
    state.lastResults = results;

    // 1. Banner & Checklist
    elBanner.className = `status-banner ${results.statusClass}`;
    elBannerText.textContent = `STATUS: ${results.verdict}`;
    elChecklist.textContent = results.checklistText;
    elChecklist.style.color = results.color;

    // 2. Canvas
    drawCanvas(results);

    // 3. Concept Panel
    const panel = buildPanelContent(results, state.viewMode, state.selectedPillar);
    elPanelTitle.textContent = panel.title;
    elPanelTitle.style.color = panel.accent;
    elPanelExplain.textContent = panel.explanation;
    elPanelMath.textContent = panel.body;
    elMathCard.style.borderColor = panel.accent;

    // 4. Sync Sliders & Status
    elSliderAngle.value = state.angleDeg.toFixed(1);
    elValAngle.textContent = `${state.angleDeg.toFixed(1)}°`;
    const selPillar = state.pillars[state.selectedPillar];
    elLabelRadius.textContent = `Radius (P${state.selectedPillar + 1})`;
    elSliderRadius.value = selPillar.radius.toFixed(1);
    elValRadius.textContent = selPillar.radius.toFixed(1);

    const blk = results.anyBlocked ? results.blockingNames : "None";
    elPillarStatus.textContent =
      `Pillars: ${state.pillars.length}/${MAX_PILLARS}   |   Selected: P${state.selectedPillar + 1}   |   Blocking: ${blk}`;

    viewButtons.forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.view === state.viewMode);
    });
  }

  // --- Controls Event Wiring ---
  elSliderAngle.addEventListener("input", () => {
    stopPatrol();
    state.angleDeg = wrapAngleDeg(parseFloat(elSliderAngle.value));
    setNotice(`Aimed Guard to ${state.angleDeg.toFixed(1)}°.`);
    renderAll();
  });

  elSliderRadius.addEventListener("input", () => {
    const idx = state.selectedPillar;
    const pillar = state.pillars[idx];
    const newR = Math.round(parseFloat(elSliderRadius.value) * 10) / 10;
    const ov = pillarOverlapsActor(pillar.pos, newR, GUARD_POS, state.playerPos);
    if (ov.overlaps) {
      setNotice(`Blocked: P${idx + 1} radius ${newR.toFixed(1)} would cover the ${ov.who}!`, true);
      elSliderRadius.value = pillar.radius.toFixed(1);
      elValRadius.textContent = pillar.radius.toFixed(1);
      return;
    }
    pillar.radius = newR;
    setNotice(`Updated P${idx + 1} radius to ${newR.toFixed(1)}.`);
    renderAll();
  });

  viewButtons.forEach((btn) => {
    btn.addEventListener("click", () => {
      state.viewMode = btn.dataset.view;
      renderAll();
    });
  });

  function applyPreset(key) {
    stopPatrol();
    const cfg = PRESETS[key];
    state.angleDeg = cfg.angleDeg;
    state.playerPos = [...cfg.playerPos];
    state.pillars = [{ pos: [...cfg.pillarPos], radius: cfg.pillarRadius }];
    state.selectedPillar = 0;
    setNotice(`Loaded ${cfg.name}.`);
    renderAll();
  }

  document.getElementById("btn-preset1").addEventListener("click", () => applyPreset("preset1"));
  document.getElementById("btn-preset2").addEventListener("click", () => applyPreset("preset2"));
  document.getElementById("btn-preset3").addEventListener("click", () => applyPreset("preset3"));

  elBtnAdd.addEventListener("click", () => {
    if (state.pillars.length >= MAX_PILLARS) {
      setNotice(`Maximum of ${MAX_PILLARS} pillars reached.`, true);
      return;
    }
    const newR = 1.0;
    const pos = findSafeNewPillarPos(GUARD_POS, state.playerPos, state.pillars, newR);
    if (!pos) {
      setNotice("No free space to add a pillar without overlapping Guard, Player, or another pillar.", true);
      return;
    }
    state.pillars.push({ pos, radius: newR });
    state.selectedPillar = state.pillars.length - 1;
    setNotice(`Added P${state.pillars.length} at (${pos[0].toFixed(1)}, ${pos[1].toFixed(1)}), r=${newR.toFixed(1)}.`);
    renderAll();
  });

  elBtnRemove.addEventListener("click", () => {
    if (state.pillars.length <= 1) {
      setNotice("At least 1 pillar must remain in the room.", true);
      return;
    }
    const removed = state.selectedPillar + 1;
    state.pillars.splice(state.selectedPillar, 1);
    state.selectedPillar = Math.min(state.selectedPillar, state.pillars.length - 1);
    setNotice(`Removed P${removed}. Selected P${state.selectedPillar + 1}.`);
    renderAll();
  });

  function patrolStep(nowMs) {
    if (!state.patrolActive) return;
    const elapsedSec = (nowMs - state.patrolStartMs) / 1000.0;
    const phase = elapsedSec * 1.45;
    state.angleDeg = wrapAngleDeg(state.patrolCenter + 60.0 * Math.sin(phase));
    renderAll();
    state.patrolRafId = requestAnimationFrame(patrolStep);
  }

  elBtnPatrol.addEventListener("click", () => {
    if (state.patrolActive) {
      stopPatrol();
      setNotice("Patrol paused.");
    } else {
      state.patrolActive = true;
      state.patrolCenter = state.angleDeg;
      state.patrolStartMs = performance.now();
      elBtnPatrol.textContent = "Pause Patrol";
      elBtnPatrol.classList.add("running");
      setNotice(`Patrol running: sweeping ±60° around ${Math.round(state.patrolCenter)}°.`);
      state.patrolRafId = requestAnimationFrame(patrolStep);
    }
  });

  // --- Pointer Dragging (Mouse & Touch) ---
  function getPointerWorld(ev) {
    const rect = canvas.getBoundingClientRect();
    return pxToWorld(ev.clientX - rect.left, ev.clientY - rect.top);
  }

  canvas.addEventListener("pointerdown", (ev) => {
    const click = getPointerWorld(ev);

    // 1. Player hit
    if (vecNorm(vecSub(click, state.playerPos)) <= 0.9) {
      state.dragTarget = { type: "player" };
      canvas.setPointerCapture(ev.pointerId);
      canvas.classList.add("dragging");
      return;
    }

    // 2. Tip of Guard arrow f
    const fTip = module1_rotate_guard(state.angleDeg).f;
    if (vecNorm(vecSub(click, fTip)) <= 0.85) {
      stopPatrol();
      state.dragTarget = { type: "aim" };
      canvas.setPointerCapture(ev.pointerId);
      canvas.classList.add("dragging");
      return;
    }

    // 3. Pillars
    for (let i = 0; i < state.pillars.length; i++) {
      const p = state.pillars[i];
      if (vecNorm(vecSub(click, p.pos)) <= Math.max(p.radius, 0.9)) {
        state.dragTarget = { type: "pillar", idx: i };
        canvas.setPointerCapture(ev.pointerId);
        canvas.classList.add("dragging");
        if (state.selectedPillar !== i) {
          state.selectedPillar = i;
          setNotice(`Selected P${i + 1}. Drag to move or adjust Radius slider.`);
          renderAll();
        }
        return;
      }
    }
  });

  canvas.addEventListener("pointermove", (ev) => {
    if (!state.dragTarget) return;
    const raw = getPointerWorld(ev);
    const mx = Math.round(clamp(raw[0], MAP_MIN, MAP_MAX) * 10) / 10;
    const my = Math.round(clamp(raw[1], MAP_MIN, MAP_MAX) * 10) / 10;
    const cand = [mx, my];

    if (state.dragTarget.type === "player") {
      const hitP = playerInsideAnyPillar(cand, state.pillars);
      if (hitP !== null) {
        setNotice(`Blocked move: Player cannot be placed inside P${hitP}!`, true);
        return;
      }
      state.playerPos = cand;
      setNotice(`Moved Player to (${mx.toFixed(1)}, ${my.toFixed(1)}).`);
      renderAll();
    } else if (state.dragTarget.type === "aim") {
      const vec = vecSub(raw, GUARD_POS);
      if (vecNorm(vec) < 0.15) return;
      state.angleDeg = wrapAngleDeg((Math.atan2(vec[1], vec[0]) * 180.0) / Math.PI);
      setNotice(`Aimed Guard to ${state.angleDeg.toFixed(1)}°.`);
      renderAll();
    } else if (state.dragTarget.type === "pillar") {
      const idx = state.dragTarget.idx;
      const pillar = state.pillars[idx];
      const ov = pillarOverlapsActor(cand, pillar.radius, GUARD_POS, state.playerPos);
      if (ov.overlaps) {
        setNotice(`Blocked move: P${idx + 1} cannot cover the ${ov.who}!`, true);
        return;
      }
      pillar.pos = cand;
      setNotice(`Moved P${idx + 1} to (${mx.toFixed(1)}, ${my.toFixed(1)}).`);
      renderAll();
    }
  });

  function endDrag() {
    state.dragTarget = null;
    canvas.classList.remove("dragging");
  }

  canvas.addEventListener("pointerup", endDrag);
  canvas.addEventListener("pointercancel", endDrag);
  window.addEventListener("resize", renderAll);

  // Initial render
  renderAll();
}

// Export math functions when imported in automated tests (Node.js)
if (typeof module !== "undefined" && module.exports) {
  module.exports = {
    GUARD_POS,
    VISION_RANGE,
    HALF_FOV_DEG,
    PRESETS,
    wrapAngleDeg,
    module1_rotate_guard,
    module2_check_vision_cone,
    module3_check_pillar_cover,
    pillarOverlapsActor,
    playerInsideAnyPillar,
    findSafeNewPillarPos,
    runDetectionPipeline,
    buildPanelContent,
  };
}
