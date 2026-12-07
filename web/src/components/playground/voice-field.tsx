"use client";

import {
  useEffect,
  useRef,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { RotateCcw } from "lucide-react";
import { useReducedMotion } from "motion/react";

import type { Selection } from "@/lib/types";
import { cn } from "@/lib/utils";

const TAU = Math.PI * 2;
const INK = [17, 17, 17] as const;
const VIOLET = [0, 7, 203] as const;
const HAIRLINE = [222, 219, 214] as const;
const LINEN = [241, 238, 233] as const;
const WARNING = [138, 90, 0] as const;

const RING_TICKS = 72;

export type VoiceFieldMood =
  | "idle"
  | "ready"
  | "running"
  | "loading"
  | "done"
  | "failed";

type VoiceFieldConfig = {
  takes: number;
  temperature: number;
  selection: Selection;
  mood: VoiceFieldMood;
  progress: number;
  peaks?: number[];
  getProgress?: () => number;
  live: boolean;
  wide: boolean;
};

type Scene = {
  time: number;
  yaw: number;
  pitch: number;
  dragYaw: number;
  dragPitch: number;
  rawX: number;
  rawY: number;
  pointerX: number;
  pointerY: number;
  pointerActive: boolean;
  dragging: boolean;
  lastX: number;
  lastY: number;
  dragDistance: number;
  pulse: number;
  level: number;
};

type Point = {
  x: number;
  y: number;
  depth: number;
};

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}

function rgba(color: readonly [number, number, number], alpha: number) {
  return `rgba(${color[0]},${color[1]},${color[2]},${alpha})`;
}

function hash(seed: number) {
  const value = Math.sin(seed * 127.1 + 311.7) * 43758.5453;
  return value - Math.floor(value);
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
): Point {
  const cosYaw = Math.cos(yaw);
  const sinYaw = Math.sin(yaw);
  const cosPitch = Math.cos(pitch);
  const sinPitch = Math.sin(pitch);

  const rotatedX = x * cosYaw + z * sinYaw;
  const rotatedZ = -x * sinYaw + z * cosYaw;
  const rotatedY = y * cosPitch - rotatedZ * sinPitch;
  const depthZ = y * sinPitch + rotatedZ * cosPitch;
  const perspective = 1 / (1 - depthZ * 0.2);

  return {
    x: centerX + rotatedX * scale * perspective,
    y: centerY + rotatedY * scale * perspective,
    depth: clamp((depthZ + 1) / 2, 0, 1),
  };
}

function surfacePoint(
  theta: number,
  phi: number,
  config: VoiceFieldConfig,
  time: number,
  level: number,
  pulse: number,
) {
  const takes = clamp(Math.round(config.takes), 1, 5);
  const temperature = clamp(config.temperature / 3, 0, 1);
  const latitude = Math.sin(theta);
  let radius = 1;

  radius +=
    0.018 * Math.sin(theta * 6 + time * 1.1) * Math.sin(phi * 3 - time * 0.7);
  radius +=
    temperature *
    0.11 *
    Math.sin(phi * 4 + time * 0.55 + theta * 3) *
    Math.sin(theta * 2);

  if (config.selection === "diverse") {
    radius +=
      0.045 *
      Math.cos(takes * phi + time * 0.25) *
      Math.pow(Math.max(0, latitude), 1.2);
  } else {
    radius += 0.018 * Math.sin(phi * 7 + theta * 5 + time * 0.8);
  }

  radius +=
    level * (0.13 + 0.055 * Math.sin(phi * 5 - time * 3.4 + theta * 2));
  radius += pulse * 0.1 * Math.sin(theta * 4 + phi * 3 + time * 4);

  return {
    x: latitude * Math.cos(phi) * radius,
    y: Math.cos(theta) * radius,
    z: latitude * Math.sin(phi) * radius,
  };
}

function localLevel(config: VoiceFieldConfig, time: number) {
  const peaks = config.peaks;
  const position = clamp(config.getProgress?.() ?? config.progress, 0, 1);

  if (peaks?.length) {
    const center = Math.round(position * (peaks.length - 1));
    const radius = Math.max(2, Math.round(peaks.length * 0.07));
    let total = 0;
    let count = 0;

    for (
      let index = Math.max(0, center - radius);
      index <= Math.min(peaks.length - 1, center + radius);
      index += 1
    ) {
      total += peaks[index];
      count += 1;
    }

    return clamp((total / Math.max(1, count)) * 1.5, 0, 1);
  }

  if (config.mood === "running") {
    return 0.17 + 0.09 * Math.sin(time * 4.6);
  }

  return 0.08 + 0.035 * Math.sin(time * 0.9);
}

function sampleWindow(peaks: number[], position: number, count: number) {
  const span = peaks.length * 0.4;
  const maxStart = Math.max(0, peaks.length - 1 - span);
  const start = clamp(position * (peaks.length - 1) - span / 2, 0, maxStart);
  const cursor = clamp(
    (position * (peaks.length - 1) - start) / Math.max(1, span),
    0,
    1,
  );
  const samples: number[] = [];

  for (let index = 0; index < count; index += 1) {
    const offset = (index / Math.max(1, count - 1)) * span;
    const raw = start + offset;
    const lower = Math.floor(raw);
    const upper = Math.min(peaks.length - 1, lower + 1);
    const amount = raw - lower;
    samples.push(
      peaks[lower] + (peaks[upper] - peaks[lower]) * amount,
    );
  }

  return { samples, cursor };
}

function idleWindow(time: number, count: number) {
  return Array.from({ length: count }, (_, index) => {
    const u = index / Math.max(1, count - 1);
    const envelope = 0.25 + 0.75 * Math.pow(Math.sin(Math.PI * u), 0.7);

    return clamp(
      (0.2 +
        0.13 * Math.sin(index * 0.47 + time * 1.1) +
        0.07 * Math.sin(index * 0.13 - time * 0.7)) *
        envelope,
      0.04,
      1,
    );
  });
}

function blobPath(
  centerX: number,
  centerY: number,
  radius: number,
  time: number,
  level: number,
  pointerX: number,
  pointerY: number,
  pointerActive: boolean,
  ring: number,
) {
  const path = new Path2D();
  const pointerAngle = Math.atan2(pointerY, pointerX);
  const pointerDistance = clamp(Math.hypot(pointerX, pointerY), 0, 1);

  for (let index = 0; index <= 120; index += 1) {
    const angle = (index / 120) * TAU;
    const breathing =
      0.038 * Math.sin(3 * angle + time * 0.34 + ring * 0.55) +
      0.024 * Math.sin(5 * angle - time * 0.27 + ring * 0.9) +
      0.012 * Math.sin(7 * angle + time * 0.61 - ring * 0.4);
    const audio = level * 0.09 * Math.sin(2 * angle - time * 2.4 + ring);
    let warp = 0;

    if (pointerActive) {
      const delta = Math.atan2(
        Math.sin(angle - pointerAngle),
        Math.cos(angle - pointerAngle),
      );
      warp =
        0.12 *
        Math.exp(-((delta / 0.62) ** 2)) *
        pointerDistance;
    }

    const localRadius =
      radius *
      (1.16 + ring * 0.045 + breathing + audio + warp);
    const x = centerX + Math.cos(angle) * localRadius;
    const y = centerY + Math.sin(angle) * localRadius;

    if (index === 0) path.moveTo(x, y);
    else path.lineTo(x, y);
  }

  path.closePath();
  return path;
}

function drawBlob(
  context: CanvasRenderingContext2D,
  centerX: number,
  centerY: number,
  radius: number,
  state: Scene,
  config: VoiceFieldConfig,
) {
  const outer = blobPath(
    centerX,
    centerY,
    radius,
    state.time,
    state.level,
    state.pointerX,
    state.pointerY,
    state.pointerActive,
    0,
  );

  context.fillStyle = rgba(LINEN, 0.5);
  context.fill(outer);

  for (let ring = 0; ring < 3; ring += 1) {
    const path = blobPath(
      centerX,
      centerY,
      radius,
      state.time,
      state.level,
      state.pointerX,
      state.pointerY,
      state.pointerActive,
      ring,
    );
    const failed = config.mood === "failed";

    context.strokeStyle = failed
      ? rgba(WARNING, 0.26 - ring * 0.06)
      : ring === 0
        ? rgba(VIOLET, 0.24)
        : rgba(INK, 0.13 - ring * 0.03);
    context.lineWidth = ring === 0 ? 0.9 : 0.6;
    context.stroke(path);
  }
}

function drawGrid(
  context: CanvasRenderingContext2D,
  width: number,
  height: number,
) {
  context.fillStyle = rgba(INK, 0.075);

  for (let x = 18; x < width; x += 28) {
    for (let y = 18; y < height; y += 28) {
      context.fillRect(x, y, 1, 1);
    }
  }

  context.strokeStyle = rgba(HAIRLINE, 0.8);
  context.lineWidth = 1;
  context.beginPath();
  context.moveTo(14, 14);
  context.lineTo(30, 14);
  context.moveTo(14, 14);
  context.lineTo(14, 30);
  context.moveTo(width - 14, 14);
  context.lineTo(width - 30, 14);
  context.moveTo(width - 14, 14);
  context.lineTo(width - 14, 30);
  context.moveTo(14, height - 14);
  context.lineTo(30, height - 14);
  context.moveTo(14, height - 14);
  context.lineTo(14, height - 30);
  context.moveTo(width - 14, height - 14);
  context.lineTo(width - 30, height - 14);
  context.moveTo(width - 14, height - 14);
  context.lineTo(width - 14, height - 30);
  context.stroke();
}

function drawOrbits(
  context: CanvasRenderingContext2D,
  centerX: number,
  centerY: number,
  radius: number,
  state: Scene,
  config: VoiceFieldConfig,
) {
  const count = clamp(Math.round(config.takes), 1, 5);
  const speed = config.mood === "running" ? 1.15 : 0.32;

  for (let index = 0; index < count; index += 1) {
    const tilt = -0.34 + index * 0.17;
    const orbitX = radius * (1.24 + index * 0.025);
    const orbitY = orbitX * (0.3 + index * 0.018);
    const angle = state.time * speed + (index / count) * TAU + 0.7;

    context.save();
    context.translate(centerX, centerY);
    context.rotate(tilt);
    context.strokeStyle = rgba(
      config.selection === "diverse" ? VIOLET : INK,
      config.selection === "diverse" ? 0.11 : 0.08,
    );
    context.lineWidth = 0.6;
    context.beginPath();
    context.ellipse(0, 0, orbitX, orbitY, 0, 0, TAU);
    context.stroke();

    const dotX = Math.cos(angle) * orbitX;
    const dotY = Math.sin(angle) * orbitY;
    context.strokeStyle = rgba(VIOLET, 0.26);
    context.beginPath();
    context.ellipse(0, 0, orbitX, orbitY, 0, angle - 0.34, angle);
    context.stroke();

    context.fillStyle = rgba(VIOLET, 0.8);
    context.beginPath();
    context.arc(dotX, dotY, 1.7, 0, TAU);
    context.fill();
    context.restore();
  }
}

function drawProgressRing(
  context: CanvasRenderingContext2D,
  centerX: number,
  centerY: number,
  radius: number,
  state: Scene,
  config: VoiceFieldConfig,
) {
  const ringRadius = radius * 1.48;
  const progress =
    config.mood === "done"
      ? 1
      : clamp(config.getProgress?.() ?? config.progress, 0, 1);

  for (let index = 0; index < RING_TICKS; index += 1) {
    const angle = (index / RING_TICKS) * TAU - Math.PI / 2;
    const major = index % 6 === 0;
    const length = major ? 4 : 2;
    const start = ringRadius;
    const end = ringRadius + length;

    context.strokeStyle = rgba(INK, major ? 0.2 : 0.1);
    context.lineWidth = major ? 0.9 : 0.6;
    context.beginPath();
    context.moveTo(
      centerX + Math.cos(angle) * start,
      centerY + Math.sin(angle) * start,
    );
    context.lineTo(
      centerX + Math.cos(angle) * end,
      centerY + Math.sin(angle) * end,
    );
    context.stroke();
  }

  context.strokeStyle = rgba(HAIRLINE, 0.9);
  context.lineWidth = 0.7;
  context.beginPath();
  context.arc(centerX, centerY, ringRadius - 3, 0, TAU);
  context.stroke();

  if (progress > 0.001) {
    const start = -Math.PI / 2;
    const end = start + TAU * progress;
    const color = config.mood === "failed" ? WARNING : VIOLET;

    context.strokeStyle = rgba(color, 0.78);
    context.lineWidth = 1.6;
    context.beginPath();
    context.arc(centerX, centerY, ringRadius - 3, start, end);
    context.stroke();

    context.fillStyle = rgba(color, 0.9);
    context.beginPath();
    context.arc(
      centerX + Math.cos(end) * (ringRadius - 3),
      centerY + Math.sin(end) * (ringRadius - 3),
      state.level > 0.25 ? 2.4 : 1.8,
      0,
      TAU,
    );
    context.fill();
  }
}

function drawOrb(
  context: CanvasRenderingContext2D,
  centerX: number,
  centerY: number,
  radius: number,
  state: Scene,
  config: VoiceFieldConfig,
) {
  const latitudeCount = 11;
  const longitudeCount = 22;
  const buckets: Array<Array<[number, number, number, number]>> = [
    [],
    [],
    [],
    [],
  ];

  function point(theta: number, phi: number) {
    const surface = surfacePoint(
      theta,
      phi,
      config,
      state.time,
      state.level,
      state.pulse,
    );
    return project(
      surface.x,
      surface.y,
      surface.z,
      state.yaw,
      state.pitch,
      centerX,
      centerY,
      radius,
    );
  }

  function segment(
    from: Point,
    to: Point,
  ) {
    const depth = (from.depth + to.depth) / 2;
    const bucket = clamp(Math.floor(depth * 4), 0, 3);
    buckets[bucket].push([from.x, from.y, to.x, to.y]);
  }

  for (let lat = 1; lat < latitudeCount; lat += 1) {
    const theta = (lat / latitudeCount) * Math.PI;
    for (let lon = 0; lon < longitudeCount; lon += 1) {
      const from = point(theta, (lon / longitudeCount) * TAU);
      const to = point(theta, ((lon + 1) / longitudeCount) * TAU);
      segment(from, to);
    }
  }

  for (let lon = 0; lon < longitudeCount; lon += 2) {
    const phi = (lon / longitudeCount) * TAU;
    for (let lat = 0; lat < latitudeCount; lat += 1) {
      const from = point((lat / latitudeCount) * Math.PI, phi);
      const to = point(((lat + 1) / latitudeCount) * Math.PI, phi);
      segment(from, to);
    }
  }

  const alphas = [0.045, 0.075, 0.11, 0.16];
  const widths = [0.55, 0.65, 0.75, 0.9];

  buckets.forEach((bucket, index) => {
    context.strokeStyle = rgba(INK, alphas[index]);
    context.lineWidth = widths[index];
    context.beginPath();
    for (const [x1, y1, x2, y2] of bucket) {
      context.moveTo(x1, y1);
      context.lineTo(x2, y2);
    }
    context.stroke();
  });

  const points: Array<{ point: Point; violet: boolean }> = [];
  for (let lat = 1; lat < latitudeCount; lat += 2) {
    const theta = (lat / latitudeCount) * Math.PI;
    for (let lon = 0; lon < longitudeCount; lon += 2) {
      const phi = (lon / longitudeCount) * TAU;
      points.push({
        point: point(theta, phi),
        violet: (lat + lon) % 7 === 0,
      });
    }
  }

  for (const { point, violet } of points) {
    context.fillStyle = violet
      ? rgba(VIOLET, 0.18 + point.depth * 0.5)
      : rgba(INK, 0.08 + point.depth * 0.26);
    context.beginPath();
    context.arc(
      point.x,
      point.y,
      0.6 + point.depth * (violet ? 1.1 : 0.75),
      0,
      TAU,
    );
    context.fill();
  }

  const scanPhi = state.time * 0.34;
  context.strokeStyle = rgba(VIOLET, 0.45);
  context.lineWidth = 1.1;
  context.beginPath();
  for (let lat = 0; lat <= latitudeCount * 2; lat += 1) {
    const projected = point((lat / (latitudeCount * 2)) * Math.PI, scanPhi);
    if (lat === 0) context.moveTo(projected.x, projected.y);
    else context.lineTo(projected.x, projected.y);
  }
  context.stroke();

  if (state.level > 0.1 || state.pulse > 0.02) {
    for (let index = 0; index < 12; index += 1) {
      const theta = 0.2 + hash(index * 4.7 + 2) * (Math.PI - 0.4);
      const phi = hash(index * 7.9 + 5) * TAU;
      const base = surfacePoint(
        theta,
        phi,
        config,
        state.time,
        state.level,
        state.pulse,
      );
      const reach =
        1 + 0.12 + state.level * 0.32 + state.pulse * 0.18 + hash(index) * 0.1;
      const tip = {
        x: base.x * reach,
        y: base.y * reach,
        z: base.z * reach,
      };
      const from = project(
        base.x,
        base.y,
        base.z,
        state.yaw,
        state.pitch,
        centerX,
        centerY,
        radius,
      );
      const to = project(
        tip.x,
        tip.y,
        tip.z,
        state.yaw,
        state.pitch,
        centerX,
        centerY,
        radius,
      );

      context.strokeStyle = rgba(VIOLET, 0.12 + from.depth * 0.4);
      context.lineWidth = 0.8;
      context.beginPath();
      context.moveTo(from.x, from.y);
      context.lineTo(to.x, to.y);
      context.stroke();
    }
  }
}

function drawWaveWindow(
  context: CanvasRenderingContext2D,
  x: number,
  y: number,
  width: number,
  height: number,
  state: Scene,
  config: VoiceFieldConfig,
) {
  const centerY = y + height / 2;
  const count = width < 300 ? 34 : 58;
  const position = clamp(config.getProgress?.() ?? config.progress, 0, 1);
  const real = Boolean(config.peaks?.length);
  const { samples, cursor } = real
    ? sampleWindow(config.peaks ?? [], position, count)
    : { samples: idleWindow(state.time, count), cursor: 0.5 };
  const gap = width / count;

  context.strokeStyle = rgba(HAIRLINE, 0.85);
  context.lineWidth = 0.7;
  context.strokeRect(x, y, width, height);

  context.strokeStyle = rgba(INK, 0.1);
  context.beginPath();
  context.moveTo(x, centerY);
  context.lineTo(x + width, centerY);
  context.stroke();

  for (let index = 0; index < count; index += 1) {
    const sample = samples[index];
    const barHeight = Math.max(1.5, sample * height * 0.82);
    const distance = Math.abs(index / (count - 1) - cursor);
    const near = distance < 0.055;
    const barX = x + (index + 0.5) * gap;

    context.fillStyle = near
      ? rgba(VIOLET, 0.9)
      : rgba(INK, 0.18 + sample * 0.34);
    context.fillRect(barX - 0.75, centerY - barHeight / 2, 1.5, barHeight);
  }

  const cursorX = x + cursor * width;
  context.strokeStyle = rgba(VIOLET, real ? 0.7 : 0.25);
  context.lineWidth = 0.9;
  context.beginPath();
  context.moveTo(cursorX, y + 4);
  context.lineTo(cursorX, y + height - 4);
  context.stroke();

  context.fillStyle = rgba(VIOLET, real ? 0.9 : 0.3);
  context.beginPath();
  context.arc(cursorX, y + 4, 2, 0, TAU);
  context.fill();
}

function drawScene(
  context: CanvasRenderingContext2D,
  width: number,
  height: number,
  state: Scene,
  config: VoiceFieldConfig,
) {
  context.clearRect(0, 0, width, height);
  drawGrid(context, width, height);

  const wide = config.wide && width >= 620;
  const centerX = wide ? width * 0.28 : width * 0.5;
  const centerY = height * 0.52;
  const radius = wide
    ? Math.min(height * 0.31, width * 0.12)
    : Math.min(width * 0.2, height * 0.28);

  drawBlob(context, centerX, centerY, radius, state, config);
  drawProgressRing(context, centerX, centerY, radius, state, config);
  drawOrbits(context, centerX, centerY, radius, state, config);
  drawOrb(context, centerX, centerY, radius, state, config);

  if (wide) {
    drawWaveWindow(
      context,
      width * 0.53,
      height * 0.24,
      width * 0.42,
      height * 0.52,
      state,
      config,
    );
  }
}

const moodLabels: Record<VoiceFieldMood, string> = {
  idle: "Idle",
  ready: "Ready",
  running: "Rendering",
  loading: "Reading WAV",
  done: "Complete",
  failed: "Audio lost",
};

export function VoiceField({
  takes,
  temperature,
  selection,
  mood,
  progress = 0,
  peaks,
  getProgress,
  live = false,
  wide = false,
  title = "Session field",
  className,
}: {
  takes: number;
  temperature: number;
  selection: Selection;
  mood: VoiceFieldMood;
  progress?: number;
  peaks?: number[];
  getProgress?: () => number;
  live?: boolean;
  wide?: boolean;
  title?: string;
  className?: string;
}) {
  const reduce = useReducedMotion();
  const animate = reduce !== true;
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const stateRef = useRef<Scene>({
    time: 0,
    yaw: -0.22,
    pitch: 0.12,
    dragYaw: 0,
    dragPitch: 0,
    rawX: 0,
    rawY: 0,
    pointerX: 0,
    pointerY: 0,
    pointerActive: false,
    dragging: false,
    lastX: 0,
    lastY: 0,
    dragDistance: 0,
    pulse: 1,
    level: 0,
  });
  const configRef = useRef<VoiceFieldConfig>({
    takes,
    temperature,
    selection,
    mood,
    progress,
    peaks,
    getProgress,
    live,
    wide,
  });
  useEffect(() => {
    configRef.current = {
      takes,
      temperature,
      selection,
      mood,
      progress,
      peaks,
      getProgress,
      live,
      wide,
    };
  });
  const dirtyRef = useRef(true);

  useEffect(() => {
    stateRef.current.pulse = 1;
    dirtyRef.current = true;
  }, [mood, takes, temperature, selection, live, wide]);

  useEffect(() => {
    dirtyRef.current = true;
  }, [progress, peaks]);

  useEffect(() => {
    const canvas = canvasRef.current;
    const context = canvas?.getContext("2d");
    if (!canvas || !context) return;

    let frame = 0;
    let last = 0;
    let width = 0;
    let height = 0;
    let visible = true;

    const resize = () => {
      const rect = canvas.getBoundingClientRect();
      const ratio = Math.min(2, window.devicePixelRatio || 1);
      width = Math.max(0, rect.width);
      height = Math.max(0, rect.height);
      canvas.width = Math.round(width * ratio);
      canvas.height = Math.round(height * ratio);
      context.setTransform(ratio, 0, 0, ratio, 0, 0);
      dirtyRef.current = true;
    };

    const observer = new ResizeObserver(resize);
    observer.observe(canvas);
    resize();

    const intersection = new IntersectionObserver(
      (entries) => {
        visible = entries[0]?.isIntersecting ?? true;
      },
      { rootMargin: "80px" },
    );
    intersection.observe(canvas);

    const onVisibility = () => {
      dirtyRef.current = true;
    };
    document.addEventListener("visibilitychange", onVisibility);

    const loop = (now: number) => {
      frame = requestAnimationFrame(loop);

      const delta = last ? Math.min(0.05, (now - last) / 1000) : 0.016;
      last = now;
      if (!visible || document.hidden || width <= 0 || height <= 0) return;

      const state = stateRef.current;
      const config = configRef.current;
      const essential = config.live || config.mood === "running";

      if (animate || essential) state.time += delta;

      const targetPointerX = state.pointerActive ? state.rawX : 0;
      const targetPointerY = state.pointerActive ? state.rawY : 0;
      const pointerEase = 1 - Math.exp(-delta * 5);
      state.pointerX += (targetPointerX - state.pointerX) * pointerEase;
      state.pointerY += (targetPointerY - state.pointerY) * pointerEase;

      const targetYaw =
        state.dragYaw +
        state.pointerX * 0.16 +
        (animate ? Math.sin(state.time * 0.2) * 0.12 : 0);
      const targetPitch =
        state.dragPitch +
        state.pointerY * 0.1 +
        (animate ? Math.sin(state.time * 0.26 + 1.1) * 0.045 : 0);
      const rotationEase = 1 - Math.exp(-delta * (state.dragging ? 10 : 4));
      state.yaw += (targetYaw - state.yaw) * rotationEase;
      state.pitch += (targetPitch - state.pitch) * rotationEase;

      const targetLevel = localLevel(config, state.time);
      state.level += (targetLevel - state.level) * (1 - Math.exp(-delta * 7));
      state.pulse *= Math.exp(-delta * 2.1);

      const settling =
        Math.abs(targetYaw - state.yaw) > 0.002 ||
        Math.abs(targetPitch - state.pitch) > 0.002 ||
        Math.abs(targetLevel - state.level) > 0.008;
      const needsFrame =
        animate ||
        essential ||
        dirtyRef.current ||
        state.pointerActive ||
        state.dragging ||
        state.pulse > 0.01 ||
        settling;

      if (!needsFrame) return;

      drawScene(context, width, height, state, config);
      dirtyRef.current = false;
    };

    frame = requestAnimationFrame(loop);

    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      intersection.disconnect();
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [animate]);

  function resetView() {
    const state = stateRef.current;
    state.dragYaw = 0;
    state.dragPitch = 0;
    state.rawX = 0;
    state.rawY = 0;
    state.pointerActive = false;
    state.pulse = 1;
    dirtyRef.current = true;
  }

  function pointerPosition(event: ReactPointerEvent<HTMLElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return { x: 0, y: 0 };

    return {
      x: clamp(((event.clientX - rect.left) / rect.width) * 2 - 1, -1, 1),
      y: clamp(((event.clientY - rect.top) / rect.height) * 2 - 1, -1, 1),
    };
  }

  function onPointerDown(event: ReactPointerEvent<HTMLDivElement>) {
    if (event.button !== 0) return;
    if ((event.target as HTMLElement).closest("button")) return;

    const state = stateRef.current;
    const position = pointerPosition(event);
    state.dragging = true;
    state.pointerActive = true;
    state.dragDistance = 0;
    state.lastX = event.clientX;
    state.lastY = event.clientY;
    state.rawX = position.x;
    state.rawY = position.y;

    try {
      event.currentTarget.setPointerCapture(event.pointerId);
    } catch {
      // Synthetic pointers may not be capturable.
    }

    dirtyRef.current = true;
  }

  function onPointerMove(event: ReactPointerEvent<HTMLDivElement>) {
    const state = stateRef.current;
    const position = pointerPosition(event);
    state.pointerActive = true;
    state.rawX = position.x;
    state.rawY = position.y;

    if (state.dragging) {
      const deltaX = event.clientX - state.lastX;
      const deltaY = event.clientY - state.lastY;
      state.lastX = event.clientX;
      state.lastY = event.clientY;
      state.dragDistance += Math.abs(deltaX) + Math.abs(deltaY);
      state.dragYaw = clamp(state.dragYaw + deltaX * 0.008, -1.1, 1.1);
      state.dragPitch = clamp(state.dragPitch - deltaY * 0.006, -0.6, 0.6);
    }

    dirtyRef.current = true;
  }

  function onPointerUp(event: ReactPointerEvent<HTMLDivElement>) {
    const state = stateRef.current;
    state.dragging = false;

    if (state.dragDistance < 4) state.pulse = 1;
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      try {
        event.currentTarget.releasePointerCapture(event.pointerId);
      } catch {
        // The browser may have released it already.
      }
    }

    dirtyRef.current = true;
  }

  function onPointerLeave() {
    const state = stateRef.current;
    if (!state.dragging) state.pointerActive = false;
    dirtyRef.current = true;
  }

  function onKeyDown(event: ReactKeyboardEvent<HTMLDivElement>) {
    const state = stateRef.current;
    const step = event.shiftKey ? 0.2 : 0.08;

    if (event.key === "ArrowLeft") {
      event.preventDefault();
      state.dragYaw = clamp(state.dragYaw - step, -1.1, 1.1);
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      state.dragYaw = clamp(state.dragYaw + step, -1.1, 1.1);
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      state.dragPitch = clamp(state.dragPitch - step * 0.7, -0.6, 0.6);
    } else if (event.key === "ArrowDown") {
      event.preventDefault();
      state.dragPitch = clamp(state.dragPitch + step * 0.7, -0.6, 0.6);
    } else if (event.key === "Home") {
      event.preventDefault();
      resetView();
      return;
    } else {
      return;
    }

    state.pulse = 0.6;
    dirtyRef.current = true;
  }

  const descriptor = live && peaks?.length
    ? "Real WAV amplitude · playing"
    : peaks?.length
      ? "Real WAV amplitude · paused"
      : mood === "running"
        ? "Rendering a real job · no audio yet"
        : mood === "loading"
          ? "Reading the real WAV · geometry only"
          : "Geometry only · drag to orbit";

  return (
    <div
      role="group"
      aria-label="Interactive session field. Drag or use the arrow keys to rotate the geometry. Double-click or use the reset button to recenter."
      tabIndex={0}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerCancel={() => {
        stateRef.current.dragging = false;
        dirtyRef.current = true;
      }}
      onPointerLeave={onPointerLeave}
      onDoubleClick={resetView}
      onKeyDown={onKeyDown}
      className={cn(
        "group/field relative touch-pan-y select-none overflow-hidden bg-white outline-none focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-electric-violet",
        className,
      )}
    >
      <canvas
        ref={canvasRef}
        aria-hidden="true"
        className="absolute inset-0 size-full cursor-grab active:cursor-grabbing"
      />

      <div className="pointer-events-none absolute inset-x-0 top-0 flex items-start justify-between gap-3 p-3">
        <div className="min-w-0">
          <p className="text-[9px] font-medium uppercase tracking-[0.09em] text-graphite">
            {title}
          </p>
          <p className="mt-1 truncate text-[10px] leading-none text-smoke">
            {takes} {takes === 1 ? "take" : "takes"} · temp{" "}
            {temperature <= 0.001 ? "0.00" : temperature.toFixed(2)} ·{" "}
            {selection === "diverse" ? "diverse" : "independent"}
          </p>
        </div>
        <span className="inline-flex shrink-0 items-center gap-1.5 border border-hairline bg-white/85 px-2 py-1 text-[9px] font-medium uppercase leading-none tracking-[0.07em] text-graphite">
          <span
            aria-hidden="true"
            className={cn(
              "size-1.5 rounded-full",
              mood === "running"
                ? "animate-pulse bg-electric-violet"
                : mood === "ready" || mood === "done"
                  ? "bg-success"
                  : mood === "failed"
                    ? "bg-warning"
                    : "bg-silver",
            )}
          />
          {moodLabels[mood]}
        </span>
      </div>

      <div className="pointer-events-none absolute inset-x-0 bottom-0 flex items-end justify-between gap-3 p-3">
        <p className="max-w-[70%] text-[9px] uppercase leading-relaxed tracking-[0.06em] text-smoke">
          {wide ? descriptor : "Drag to orbit · use ↺ to reset"}
        </p>
        <button
          type="button"
          aria-label="Reset field view"
          onPointerDown={(event) => event.stopPropagation()}
          onClick={(event) => {
            event.stopPropagation();
            resetView();
          }}
          className="pointer-events-auto inline-flex size-7 items-center justify-center border border-hairline bg-white/85 text-graphite transition-colors hover:border-ink hover:text-ink focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-electric-violet"
        >
          <RotateCcw className="size-3" />
        </button>
      </div>

      {wide && peaks?.length ? (
        <div className="pointer-events-none absolute bottom-3 left-[53%] hidden text-[9px] uppercase tracking-[0.07em] text-smoke sm:block">
          {live ? "Waveform window / live" : "Waveform window / paused"}
        </div>
      ) : null}
    </div>
  );
}
