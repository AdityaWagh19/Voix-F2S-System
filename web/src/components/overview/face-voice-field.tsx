"use client";

import { useEffect, useRef, type PointerEvent as ReactPointerEvent } from "react";

import {
  FACE_MESH_CONTOURS,
  FACE_MESH_POINTS,
} from "@/components/face-mesh-data";

const INK: readonly [number, number, number] = [17, 17, 17];
const VIOLET: readonly [number, number, number] = [0, 7, 203];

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

const CONTOURS = FACE_MESH_CONTOURS.split("M")
  .filter(Boolean)
  .map((segment) => {
    const numbers = segment.match(/-?\d+(?:\.\d+)?/g)?.map(Number) ?? [];
    const points: Array<[number, number, number]> = [];

    for (let index = 0; index + 1 < numbers.length; index += 2) {
      const x = numbers[index];
      const y = numbers[index + 1];
      points.push([x, y, nearestDepth(x, y)]);
    }

    return points;
  });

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

function project(
  x: number,
  y: number,
  z: number,
  yaw: number,
  pitch: number,
  centerX: number,
  centerY: number,
  scale: number,
) {
  const nx = (x - 100) / 100;
  const ny = (y - 100) / 100;
  const nz = (z - 50) / 50;

  const cosYaw = Math.cos(yaw);
  const sinYaw = Math.sin(yaw);
  const rotatedX = nx * cosYaw + nz * sinYaw;
  const rotatedZ = -nx * sinYaw + nz * cosYaw;

  const cosPitch = Math.cos(pitch);
  const sinPitch = Math.sin(pitch);
  const rotatedY = ny * cosPitch - rotatedZ * sinPitch;
  const depthZ = ny * sinPitch + rotatedZ * cosPitch;

  const perspective = 1 / (1 - depthZ * 0.16);

  return {
    x: centerX + rotatedX * scale * perspective,
    y: centerY + rotatedY * scale * perspective,
    depth: clamp((depthZ + 1) / 2, 0, 1),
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
  lastX: number;
  lastY: number;
  pointerX: number;
  pointerY: number;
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
    state.morph += (targetMorph - state.morph) * (1 - Math.exp(-delta * 3.4));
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
  const targetYaw = idleYaw + state.dragYaw + state.pointerX * 0.1;
  const targetPitch = idlePitch + state.dragPitch + state.pointerY * 0.06;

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
      ? "rgba(0,7,203,0.55)"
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

  const contourAlpha = (1 - smoothstep(clamp(state.morph * 1.2, 0, 1))) * 0.26;

  if (contourAlpha > 0.005) {
    context.strokeStyle = `rgba(17,17,17,${contourAlpha})`;
    context.lineWidth = 0.8;

    for (const path of CONTOURS) {
      context.beginPath();

      for (let index = 0; index < path.length; index += 1) {
        const [x, y, z] = path[index];
        const point = project(
          x,
          y,
          z,
          state.yaw,
          state.pitch,
          faceCenterX,
          faceCenterY,
          faceScale,
        );

        if (index === 0) context.moveTo(point.x, point.y);
        else context.lineTo(point.x, point.y);
      }

      context.stroke();
    }
  }

  const activeCandidate = blendCandidate(state.lane);
  const activeLaneY = waveCenterY + (state.lane - 1) * laneGap;

  for (let index = 0; index < FACE_MESH_POINTS.length; index += 1) {
    const [x, y, z] = FACE_MESH_POINTS[index];
    const face = project(
      x,
      y,
      z,
      state.yaw,
      state.pitch,
      faceCenterX,
      faceCenterY,
      faceScale,
    );

    const delay = ((index % 24) / 24) * 0.2;
    const local = smoothstep(
      clamp((state.morph - delay) / (1 - delay), 0, 1),
    );
    const u = index / (FACE_MESH_POINTS.length - 1);
    const targetX =
      waveStart +
      u * (waveEnd - waveStart) +
      (hash(index * 3 + 1) - 0.5) * 1.6;
    const targetY =
      activeLaneY +
      waveAt(u, activeCandidate, phase + state.lane * 1.7) *
        waveAmp *
        activeCandidate.amp +
      (hash(index * 3 + 7) - 0.5) * 1.6;

    const arc = Math.sin(Math.PI * local) * (compact ? 12 : 20);
    const pointX =
      lerp(face.x, targetX, local) + (hash(index * 5 + 3) - 0.5) * arc;
    const pointY =
      lerp(face.y, targetY, local) + (hash(index * 5 + 11) - 0.5) * arc;

    const color: readonly [number, number, number] = [
      lerp(INK[0], VIOLET[0], local),
      lerp(INK[1], VIOLET[1], local),
      lerp(INK[2], VIOLET[2], local),
    ];
    const faceAlpha = 0.3 + face.depth * 0.65;
    const alpha = lerp(faceAlpha, 0.9, local);
    const radius =
      lerp(0.65 + face.depth * 0.75, 0.95, local) *
      (KEY_POINTS.has(index) && local < 0.2 ? 1.35 : 1);

    context.fillStyle = rgba(color, alpha);
    context.beginPath();
    context.arc(pointX, pointY, radius, 0, Math.PI * 2);
    context.fill();
  }

  if (state.active !== null) {
    const candidate = CANDIDATES[state.active];
    const laneY = waveCenterY + (state.active - 1) * laneGap;

    context.strokeStyle = `rgba(0,7,203,${0.25 + state.morph * 0.55})`;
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
    lastX: 0,
    lastY: 0,
    pointerX: 0,
    pointerY: 0,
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
    state.lastX = event.clientX;
    state.lastY = event.clientY;
    event.currentTarget.setPointerCapture(event.pointerId);
  };

  const handlePointerMove = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    const state = stateRef.current;
    const rect = event.currentTarget.getBoundingClientRect();

    state.pointerX = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    state.pointerY = ((event.clientY - rect.top) / rect.height) * 2 - 1;

    if (!state.dragging) return;

    const deltaX = event.clientX - state.lastX;
    const deltaY = event.clientY - state.lastY;
    state.lastX = event.clientX;
    state.lastY = event.clientY;
    state.dragYaw = clamp(state.dragYaw + deltaX * 0.008, -0.9, 0.9);
    state.dragPitch = clamp(state.dragPitch - deltaY * 0.006, -0.5, 0.5);
  };

  const handlePointerEnd = (event: ReactPointerEvent<HTMLCanvasElement>) => {
    const state = stateRef.current;
    state.dragging = false;

    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
  };

  const handlePointerLeave = () => {
    const state = stateRef.current;
    state.pointerX = 0;
    state.pointerY = 0;
  };

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className="h-full w-full cursor-grab touch-pan-y active:cursor-grabbing"
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerEnd}
      onPointerCancel={handlePointerEnd}
      onPointerLeave={handlePointerLeave}
    />
  );
}
