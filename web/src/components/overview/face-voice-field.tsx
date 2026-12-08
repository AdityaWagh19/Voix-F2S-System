"use client";

import { useEffect, useRef, type PointerEvent as ReactPointerEvent } from "react";

import {
  FACE_MESH_CONTOURS,
  FACE_MESH_OVAL,
  FACE_MESH_POINTS,
  FACE_MESH_TESSERATION,
} from "@/components/face-mesh-data";

const INK: readonly [number, number, number] = [17, 17, 17];
const ELECTRIC_BLUE: readonly [number, number, number] = [0, 0, 255];

type Candidate = {
  freq: number;
  amp: number;
  phase: number;
};

const CANDIDATES: Candidate[] = [
  { freq: 2.9, amp: 1, phase: 0.2 },
  { freq: 3.8, amp: 0.84, phase: 1.9 },
  { freq: 4.9, amp: 0.68, phase: 3.4 },
];

// Eye centres, nose tip, mouth centre, and chin.
const KEY_POINTS = new Set([33, 263, 2, 18, 152]);

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}

function lerp(from: number, to: number, amount: number) {
  return from + (to - from) * amount;
}

function smoothstep(value: number) {
  return value * value * (3 - 2 * value);
}

function hash(seed: number) {
  const value = Math.sin(seed * 127.1 + 311.7) * 43758.5453;
  return value - Math.floor(value);
}

function rgba(color: readonly [number, number, number], alpha: number) {
  return `rgba(${color[0]},${color[1]},${color[2]},${alpha})`;
}

function nearestDepth(x: number, y: number) {
  let depth = 50;
  let distance = Number.POSITIVE_INFINITY;

  for (const [px, py, pz] of FACE_MESH_POINTS) {
    const next = (px - x) ** 2 + (py - y) ** 2;
    if (next < distance) {
      distance = next;
      depth = pz;
    }
  }

  return depth;
}

function parsePath(path: string) {
  const numbers = path.match(/-?\d+(?:\.\d+)?/g)?.map(Number) ?? [];
  const points: Array<[number, number, number]> = [];

  for (let index = 0; index + 1 < numbers.length; index += 2) {
    const x = numbers[index];
    const y = numbers[index + 1];
    points.push([x, y, nearestDepth(x, y)]);
  }

  return points;
}

const CONTOURS = FACE_MESH_CONTOURS.split("M")
  .filter(Boolean)
  .map((segment) => parsePath(segment));
const OVAL = parsePath(FACE_MESH_OVAL);

type MeshSegment = {
  from: [number, number, number];
  to: [number, number, number];
};

// A sparse wireframe gives the point cloud depth without turning the hero into
// a dense technical diagram.
const TESSERATION = FACE_MESH_TESSERATION.split("M")
  .filter(Boolean)
  .map((segment, index): MeshSegment | null => {
    if (hash(index * 3.7 + 4.1) < 0.36) return null;

    const numbers = segment.match(/-?\d+(?:\.\d+)?/g)?.map(Number) ?? [];
    if (numbers.length < 4) return null;

    const [x1, y1, x2, y2] = numbers;

    return {
      from: [x1, y1, nearestDepth(x1, y1)],
      to: [x2, y2, nearestDepth(x2, y2)],
    };
  })
  .filter((segment): segment is MeshSegment => segment !== null);

// Only a share of the landmarks leave the face. Their resting counterparts stay
// behind, so the face keeps its structure while the selected lane fills in.
const TRAVELERS = FACE_MESH_POINTS.map(([x], index) => ({
  travels: hash(index * 7.13 + 5.2) > 0.58,
  delay: (1 - x / 200) * 0.22 + hash(index * 3.1 + 9) * 0.06,
  bow: (hash(index * 11.7 + 3) - 0.5) * 2,
}));

function blendCandidate(lane: number): Candidate {
  const position = clamp(lane, 0, CANDIDATES.length - 1);
  const lower = Math.floor(position);
  const upper = Math.min(CANDIDATES.length - 1, lower + 1);
  const amount = position - lower;

  return {
    freq: lerp(CANDIDATES[lower].freq, CANDIDATES[upper].freq, amount),
    amp: lerp(CANDIDATES[lower].amp, CANDIDATES[upper].amp, amount),
    phase: lerp(CANDIDATES[lower].phase, CANDIDATES[upper].phase, amount),
  };
}

function waveAt(u: number, candidate: Candidate, phase: number) {
  const envelope = Math.pow(Math.sin(Math.PI * u), 0.55);

  return (
    (Math.sin(u * Math.PI * 2 * candidate.freq + phase) * 0.58 +
      Math.sin(u * Math.PI * 2 * candidate.freq * 2.17 - phase * 1.35) * 0.24 +
      Math.sin(u * Math.PI * 2 * candidate.freq * 0.53 + phase * 0.7) * 0.18) *
    envelope
  );
}

function createProjector(
  yaw: number,
  pitch: number,
  centerX: number,
  centerY: number,
  scale: number,
) {
  const cosYaw = Math.cos(yaw);
  const sinYaw = Math.sin(yaw);
  const cosPitch = Math.cos(pitch);
  const sinPitch = Math.sin(pitch);

  return (x: number, y: number, z: number) => {
    const nx = (x - 100) / 100;
    const ny = (y - 100) / 100;
    const nz = (z - 50) / 50;

    const rotatedX = nx * cosYaw + nz * sinYaw;
    const rotatedZ = -nx * sinYaw + nz * cosYaw;
    const rotatedY = ny * cosPitch - rotatedZ * sinPitch;
    const depthZ = ny * sinPitch + rotatedZ * cosPitch;
    const perspective = 1 / (1 - depthZ * 0.16);

    return {
      x: centerX + rotatedX * scale * perspective,
      y: centerY + rotatedY * scale * perspective,
      depth: clamp((depthZ + 1) / 2, 0, 1),
    };
  };
}

type SceneState = {
  active: number | null;
  animate: boolean;
  time: number;
  morph: number;
  lane: number;
  yaw: number;
  pitch: number;
  dragYaw: number;
  dragPitch: number;
  dragging: boolean;
  dragDistance: number;
  lastX: number;
  lastY: number;
  pointerX: number;
  pointerY: number;
  pointerActive: boolean;
  scan: number;
};

function draw(
  context: CanvasRenderingContext2D,
  state: SceneState,
  width: number,
  height: number,
  delta: number,
) {
  if (width <= 0 || height <= 0) return;

  const compact = width < 560;
  const targetMorph = state.active === null ? 0 : 1;
  const targetLane = state.active ?? 1;

  if (delta > 0) {
    state.morph += (targetMorph - state.morph) * (1 - Math.exp(-delta * 2.2));
    state.lane += (targetLane - state.lane) * (1 - Math.exp(-delta * 5));
    if (Math.abs(targetMorph - state.morph) < 0.001) state.morph = targetMorph;
    if (Math.abs(targetLane - state.lane) < 0.001) state.lane = targetLane;
  } else {
    state.morph = targetMorph;
    state.lane = targetLane;
  }

  const idleYaw =
    state.animate && !state.dragging ? Math.sin(state.time * 0.35) * 0.1 : 0;
  const idlePitch =
    state.animate && !state.dragging
      ? Math.sin(state.time * 0.29 + 1.2) * 0.045
      : 0;
  const targetYaw = idleYaw + state.dragYaw + state.pointerX * 0.13;
  const targetPitch = idlePitch + state.dragPitch + state.pointerY * 0.075;

  if (delta > 0) {
    state.yaw += (targetYaw - state.yaw) * (1 - Math.exp(-delta * 6));
    state.pitch += (targetPitch - state.pitch) * (1 - Math.exp(-delta * 6));
  } else {
    state.yaw = targetYaw;
    state.pitch = targetPitch;
  }

  const phase = state.animate ? state.time * 1.1 : 0;

  context.clearRect(0, 0, width, height);

  const faceScale = compact
    ? Math.min(width * 0.3, height * 0.26)
    : Math.min(width * 0.24, height * 0.42);
  const faceCenterX = compact ? width * 0.5 : width * 0.27;
  const faceCenterY = compact ? height * 0.31 : height * 0.5;
  const waveStart = compact ? width * 0.08 : width * 0.56;
  const waveEnd = compact ? width * 0.92 : width * 0.94;
  const waveCenterY = compact ? height * 0.78 : height * 0.5;
  const laneGap = compact ? 42 : 62;
  const waveAmp = compact ? 18 : 28;
  const scanBand = compact ? 13 : 19;
  const projectPoint = createProjector(
    state.yaw,
    state.pitch,
    faceCenterX,
    faceCenterY,
    faceScale,
  );

  // The scan follows the pointer when it is inside the field, then eases back
  // into its own slow top-to-bottom sweep.
  const pointerScan = clamp((state.pointerY + 1) / 2, 0, 1);
  const idleScan = state.animate
    ? (Math.sin(state.time * 0.55 - Math.PI / 2) + 1) / 2
    : 0.5;
  const targetScan =
    state.animate && state.pointerActive ? pointerScan : idleScan;

  if (delta > 0) {
    state.scan +=
      (targetScan - state.scan) *
      (1 - Math.exp(-delta * (state.pointerActive ? 10 : 4.5)));
  } else {
    state.scan = targetScan;
  }

  const scanY =
    faceCenterY + lerp(-0.68, 0.76, state.scan) * faceScale;

  context.save();
  context.strokeStyle = "rgba(222,219,214,0.9)";
  context.lineWidth = 1;
  context.beginPath();

  if (compact) {
    context.moveTo(width * 0.12, height * 0.58);
    context.lineTo(width * 0.88, height * 0.58);
  } else {
    context.moveTo(width * 0.47, height * 0.16);
    context.lineTo(width * 0.47, height * 0.84);
  }

  context.stroke();
  context.restore();

  for (let lane = 0; lane < CANDIDATES.length; lane += 1) {
    const candidate = CANDIDATES[lane];
    const laneY = waveCenterY + (lane - 1) * laneGap;
    const isActive = state.active === lane;
    const laneAlpha =
      state.active === null ? 0.22 : isActive ? 0.42 : 0.1;

    context.strokeStyle = `rgba(88,88,88,${laneAlpha})`;
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(waveStart, laneY);
    context.lineTo(waveEnd, laneY);
    context.stroke();

    context.strokeStyle = isActive
      ? "rgba(0,0,255,0.55)"
      : `rgba(88,88,88,${laneAlpha})`;
    context.lineWidth = isActive ? 1.2 : 1;
    context.beginPath();

    for (let index = 0; index <= 80; index += 1) {
      const u = index / 80;
      const x = waveStart + u * (waveEnd - waveStart);
      const y =
        laneY +
        waveAt(u, candidate, phase + lane * 1.7) * waveAmp * candidate.amp;

      if (index === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    }

    context.stroke();
  }

  const meshAlpha =
    (state.active === null ? 0.06 : 0.042) +
    (state.pointerActive ? 0.012 : 0);

  context.strokeStyle = `rgba(88,88,88,${meshAlpha})`;
  context.lineWidth = 0.5;
  context.beginPath();

  for (const segment of TESSERATION) {
    const from = projectPoint(...segment.from);
    const to = projectPoint(...segment.to);
    context.moveTo(from.x, from.y);
    context.lineTo(to.x, to.y);
  }

  context.stroke();

  const contourAlpha = 0.27 - state.morph * 0.05;

  if (contourAlpha > 0.005) {
    for (const path of CONTOURS) {
      let distance = Number.POSITIVE_INFINITY;

      for (const [x, y, z] of path) {
        const point = projectPoint(x, y, z);
        distance = Math.min(distance, Math.abs(point.y - scanY));
      }

      const glow =
        Math.exp(-((distance / scanBand) ** 2)) *
        (state.active === null ? 0.65 : 0.4);
      const color: readonly [number, number, number] = [
        lerp(INK[0], ELECTRIC_BLUE[0], glow),
        lerp(INK[1], ELECTRIC_BLUE[1], glow),
        lerp(INK[2], ELECTRIC_BLUE[2], glow),
      ];

      context.strokeStyle = rgba(color, contourAlpha + glow * 0.14);
      context.lineWidth = 0.8 + glow * 0.3;
      context.beginPath();

      for (let index = 0; index < path.length; index += 1) {
        const [x, y, z] = path[index];
        const point = projectPoint(x, y, z);

        if (index === 0) context.moveTo(point.x, point.y);
        else context.lineTo(point.x, point.y);
      }

      context.stroke();
    }
  }

  // Intersecting the projected face oval keeps the scanner inside the
  // silhouette as the face turns.
  const projectedOval = OVAL.map(([x, y, z]) => projectPoint(x, y, z));
  let scanLeft = Number.POSITIVE_INFINITY;
  let scanRight = Number.NEGATIVE_INFINITY;

  for (let index = 0; index < projectedOval.length; index += 1) {
    const start = projectedOval[index];
    const end = projectedOval[(index + 1) % projectedOval.length];

    if (
      (start.y <= scanY && end.y > scanY) ||
      (end.y <= scanY && start.y > scanY)
    ) {
      const amount = (scanY - start.y) / (end.y - start.y);
      const x = lerp(start.x, end.x, amount);
      scanLeft = Math.min(scanLeft, x);
      scanRight = Math.max(scanRight, x);
    }
  }

  if (scanRight > scanLeft) {
    const scanAlpha =
      (state.active === null ? 0.34 : 0.22) +
      (state.pointerActive ? 0.1 : 0);

    context.strokeStyle = rgba(ELECTRIC_BLUE, scanAlpha);
    context.lineWidth = 1;
    context.beginPath();
    context.moveTo(scanLeft, scanY);
    context.lineTo(scanRight, scanY);
    context.stroke();

    context.strokeStyle = rgba(ELECTRIC_BLUE, scanAlpha * 0.55);
    context.beginPath();
    context.moveTo(scanLeft, scanY - 3);
    context.lineTo(scanLeft, scanY + 3);
    context.moveTo(scanRight, scanY - 3);
    context.lineTo(scanRight, scanY + 3);
    context.stroke();
  }

  if (state.active !== null) {
    const candidate = CANDIDATES[state.active];
    const laneY = waveCenterY + (state.active - 1) * laneGap;

    context.strokeStyle = `rgba(0,0,255,${0.25 + state.morph * 0.55})`;
    context.lineWidth = 1.5;
    context.beginPath();

    for (let index = 0; index <= 120; index += 1) {
      const u = index / 120;
      const x = waveStart + u * (waveEnd - waveStart);
      const y =
        laneY +
        waveAt(u, candidate, phase + state.active * 1.7) *
          waveAmp *
          candidate.amp;

      if (index === 0) context.moveTo(x, y);
      else context.lineTo(x, y);
    }

    context.stroke();
  }

  const activeCandidate = blendCandidate(state.lane);
  const activeLaneY = waveCenterY + (state.lane - 1) * laneGap;
  const settledFade = 1 - state.morph * 0.38;

  for (let index = 0; index < FACE_MESH_POINTS.length; index += 1) {
    const [x, y, z] = FACE_MESH_POINTS[index];
    const face = projectPoint(x, y, z);
    const scanGlow =
      Math.exp(-(((face.y - scanY) / scanBand) ** 2)) *
      (state.active === null ? 0.72 : 0.45);

    // Every landmark keeps its place on the face. The violet point below is a
    // second copy that leaves for the waveform, so the face never distorts.
    const faceAlpha = Math.min(
      1,
      (0.3 + face.depth * 0.62) * settledFade + scanGlow * 0.15,
    );
    const radius =
      (0.65 + face.depth * 0.75) *
      (KEY_POINTS.has(index) ? 1.35 : 1) *
      (1 + scanGlow * 0.3 + (state.pointerActive ? 0.04 : 0));
    const color: readonly [number, number, number] = [
      lerp(INK[0], ELECTRIC_BLUE[0], scanGlow),
      lerp(INK[1], ELECTRIC_BLUE[1], scanGlow),
      lerp(INK[2], ELECTRIC_BLUE[2], scanGlow),
    ];

    context.fillStyle = rgba(color, faceAlpha);
    context.beginPath();
    context.arc(face.x, face.y, radius, 0, Math.PI * 2);
    context.fill();

    const traveler = TRAVELERS[index];
    if (!traveler.travels) continue;

    const local = smoothstep(
      clamp((state.morph - traveler.delay) / (1 - traveler.delay), 0, 1),
    );
    if (local < 0.01) continue;

    const u = clamp(x / 200, 0, 1);
    const targetX =
      waveStart +
      u * (waveEnd - waveStart) +
      (hash(index * 3 + 1) - 0.5) * 1.4;
    const targetY =
      activeLaneY +
      waveAt(u, activeCandidate, phase + state.lane * 1.7) *
        waveAmp *
        activeCandidate.amp +
      (hash(index * 3 + 7) - 0.5) * 1.4;

    const arc = Math.sin(Math.PI * local);
    const pointX =
      lerp(face.x, targetX, local) +
      traveler.bow * arc * (compact ? 6 : 9);
    const pointY =
      lerp(face.y, targetY, local) +
      traveler.bow * arc * (compact ? 7 : 11);

    const travelColor: readonly [number, number, number] = [
      lerp(INK[0], ELECTRIC_BLUE[0], local),
      lerp(INK[1], ELECTRIC_BLUE[1], local),
      lerp(INK[2], ELECTRIC_BLUE[2], local),
    ];
    const alpha = lerp(0.3, 0.95, local);
    const travelRadius = lerp(radius * 0.9, 1.1, local);

    context.fillStyle = rgba(travelColor, alpha);
    context.beginPath();
    context.arc(pointX, pointY, travelRadius, 0, Math.PI * 2);
    context.fill();
  }
}

export function FaceVoiceField({
  active,
  animate = true,
}: {
  active: number | null;
  animate?: boolean;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const activeRef = useRef(active);
  const stateRef = useRef<SceneState>({
    active,
    animate,
    time: 0,
    morph: 0,
    lane: 1,
    yaw: 0,
    pitch: 0,
    dragYaw: 0,
    dragPitch: 0,
    dragging: false,
    dragDistance: 0,
    lastX: 0,
    lastY: 0,
    pointerX: 0,
    pointerY: 0,
    pointerActive: false,
    scan: 0,
  });
  const sizeRef = useRef({ width: 0, height: 0 });

  useEffect(() => {
    activeRef.current = active;
    stateRef.current.active = active;
  }, [active]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const parent = canvas?.parentElement;
    const context = canvas?.getContext("2d");

    if (!canvas || !parent || !context) return;

    const state = stateRef.current;
    state.animate = animate;
    state.active = activeRef.current;

    const resize = () => {
      const rect = parent.getBoundingClientRect();
      const width = Math.max(1, Math.round(rect.width));
      const height = Math.max(1, Math.round(rect.height));
      const dpr = Math.min(window.devicePixelRatio || 1, 2);

      sizeRef.current = { width, height };
      canvas.width = Math.round(width * dpr);
      canvas.height = Math.round(height * dpr);
      canvas.style.width = `${width}px`;
      canvas.style.height = `${height}px`;
      context.setTransform(dpr, 0, 0, dpr, 0, 0);
      draw(context, state, width, height, 0);
    };

    const observer = new ResizeObserver(resize);
    observer.observe(parent);
    resize();

    let frame = 0;
    let last = performance.now();

    const loop = (now: number) => {
      const delta = Math.min(0.05, (now - last) / 1000);
      last = now;
      state.time += delta;
      draw(context, state, sizeRef.current.width, sizeRef.current.height, delta);
      frame = requestAnimationFrame(loop);
    };

    if (animate) frame = requestAnimationFrame(loop);

    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
    };
  }, [animate]);

  useEffect(() => {
    if (animate) return;

    const canvas = canvasRef.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context) return;

    const { width, height } = sizeRef.current;
    stateRef.current.active = active;
    draw(context, stateRef.current, width, height, 0);
  }, [active, animate]);

  const handlePointerDown = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    const state = stateRef.current;
    state.dragging = true;
    state.dragDistance = 0;
    state.pointerActive = true;
    state.lastX = event.clientX;
    state.lastY = event.clientY;
    event.currentTarget.setPointerCapture(event.pointerId);
  };

  const handlePointerMove = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    const state = stateRef.current;
    const rect = event.currentTarget.getBoundingClientRect();

    state.pointerActive = true;
    state.pointerX = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    state.pointerY = ((event.clientY - rect.top) / rect.height) * 2 - 1;

    if (!state.dragging) return;

    const deltaX = event.clientX - state.lastX;
    const deltaY = event.clientY - state.lastY;
    state.lastX = event.clientX;
    state.lastY = event.clientY;
    state.dragDistance += Math.abs(deltaX) + Math.abs(deltaY);
    state.dragYaw = clamp(state.dragYaw + deltaX * 0.008, -0.9, 0.9);
    state.dragPitch = clamp(state.dragPitch - deltaY * 0.006, -0.5, 0.5);
  };

  const handlePointerEnd = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    const state = stateRef.current;
    state.dragging = false;

    // A tap recenters the view; a drag leaves the chosen angle in place.
    if (state.dragDistance < 4) {
      state.dragYaw = 0;
      state.dragPitch = 0;
    }

    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
  };

  const handlePointerEnter = () => {
    stateRef.current.pointerActive = true;
  };

  const handlePointerLeave = () => {
    const state = stateRef.current;
    state.pointerActive = false;
    state.pointerX = 0;
    state.pointerY = 0;
  };

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="h-full w-full cursor-grab touch-pan-y active:cursor-grabbing"
      onPointerDown={handlePointerDown}
      onPointerEnter={handlePointerEnter}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerEnd}
      onPointerCancel={handlePointerEnd}
      onPointerLeave={handlePointerLeave}
    />
  );
}
