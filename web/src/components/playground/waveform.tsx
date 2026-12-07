"use client";

import { useEffect, useRef, useState } from "react";

import { formatSeconds } from "@/lib/format";
import { cn } from "@/lib/utils";

const PEAK_COUNT = 168;
const WAVEFORM_CACHE = new Map<string, Promise<WaveformData>>();
const BLOB_CACHE = new Map<string, Promise<Blob>>();
const OBJECT_URL_CACHE = new Map<string, Promise<string>>();
const MAX_BLOB_CACHE = 24;
const MAX_OBJECT_URLS = 24;

export type WaveformData = {
  peaks: number[];
  duration: number;
};

type WaveformState = {
  src: string | null;
  status: "idle" | "loading" | "ready" | "error";
  data: WaveformData | null;
};

let audioContext: AudioContext | null = null;

function getAudioContext() {
  audioContext ??= new AudioContext();
  return audioContext;
}

function summarize(buffer: AudioBuffer) {
  const channel = buffer.getChannelData(0);
  const block = Math.max(1, Math.floor(channel.length / PEAK_COUNT));
  const peaks: number[] = [];
  let loudest = 0;

  for (let index = 0; index < PEAK_COUNT; index += 1) {
    const start = index * block;
    const end = Math.min(channel.length, start + block);
    let peak = 0;

    for (let cursor = start; cursor < end; cursor += 1) {
      const value = Math.abs(channel[cursor]);
      if (value > peak) peak = value;
    }

    peaks.push(peak);
    if (peak > loudest) loudest = peak;
  }

  return peaks.map((peak) =>
    loudest > 0 ? Math.max(0.02, Math.pow(peak / loudest, 0.72)) : 0.02,
  );
}

function loadBlob(src: string) {
  const cached = BLOB_CACHE.get(src);
  if (cached) return cached;

  const pending = fetch(src, { cache: "no-store" })
    .then(async (response) => {
      if (!response.ok) {
        throw new Error(`Audio request failed with ${response.status}.`);
      }
      return response.blob();
    })
    .catch((error: unknown) => {
      BLOB_CACHE.delete(src);
      throw error;
    });

  BLOB_CACHE.set(src, pending);

  if (BLOB_CACHE.size > MAX_BLOB_CACHE) {
    const oldest = BLOB_CACHE.keys().next().value;
    if (oldest && oldest !== src) BLOB_CACHE.delete(oldest);
  }

  return pending;
}

function loadObjectUrl(src: string) {
  const cached = OBJECT_URL_CACHE.get(src);
  if (cached) {
    // Keep the most recently used source at the end of the cache.
    OBJECT_URL_CACHE.delete(src);
    OBJECT_URL_CACHE.set(src, cached);
    return cached;
  }

  const pending = loadBlob(src)
    .then((blob) => URL.createObjectURL(blob))
    .catch((error: unknown) => {
      OBJECT_URL_CACHE.delete(src);
      throw error;
    });

  OBJECT_URL_CACHE.set(src, pending);

  if (OBJECT_URL_CACHE.size > MAX_OBJECT_URLS) {
    const oldest = OBJECT_URL_CACHE.entries().next().value;
    if (oldest) {
      const [oldestSrc, oldestPending] = oldest;
      if (oldestSrc !== src) {
        OBJECT_URL_CACHE.delete(oldestSrc);
        void oldestPending
          .then((url) => URL.revokeObjectURL(url))
          .catch(() => undefined);
      }
    }
  }

  return pending;
}

async function decodeWaveform(src: string): Promise<WaveformData> {
  const blob = await loadBlob(src);
  const buffer = await getAudioContext().decodeAudioData(
    await blob.arrayBuffer(),
  );

  return { peaks: summarize(buffer), duration: buffer.duration };
}

function loadWaveform(src: string) {
  const cached = WAVEFORM_CACHE.get(src);
  if (cached) return cached;

  const pending = decodeWaveform(src).catch((error: unknown) => {
    WAVEFORM_CACHE.delete(src);
    throw error;
  });
  WAVEFORM_CACHE.set(src, pending);
  return pending;
}

export function useObjectUrl(src: string | null) {
  const [result, setResult] = useState<{
    src: string | null;
    url: string | null;
    status: "idle" | "loading" | "ready" | "error";
  }>({ src: null, url: null, status: "idle" });

  useEffect(() => {
    if (!src) return;

    let cancelled = false;

    loadObjectUrl(src)
      .then((url) => {
        if (!cancelled) setResult({ src, url, status: "ready" });
      })
      .catch(() => {
        if (!cancelled) setResult({ src, url: null, status: "error" });
      });

    return () => {
      cancelled = true;
    };
  }, [src]);

  if (!src) return { url: null, status: "idle" as const };
  if (result.src !== src) return { url: null, status: "loading" as const };
  return { url: result.url, status: result.status };
}

export function useWaveform(src: string | null) {
  const [result, setResult] = useState<WaveformState>({
    src: null,
    status: "idle",
    data: null,
  });

  useEffect(() => {
    if (!src) return;

    let cancelled = false;

    loadWaveform(src)
      .then((data) => {
        if (!cancelled) setResult({ src, status: "ready", data });
      })
      .catch(() => {
        if (!cancelled) setResult({ src, status: "error", data: null });
      });

    return () => {
      cancelled = true;
    };
  }, [src]);

  if (!src) {
    return { status: "idle" as const, data: null };
  }

  if (result.src !== src) {
    return { status: "loading" as const, data: null };
  }

  return { status: result.status, data: result.data };
}

function paint(
  canvas: HTMLCanvasElement,
  peaks: number[],
  progress: number,
) {
  const rect = canvas.getBoundingClientRect();
  const ratio = window.devicePixelRatio || 1;
  const width = Math.max(1, Math.round(rect.width * ratio));
  const height = Math.max(1, Math.round(rect.height * ratio));

  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;

  const context = canvas.getContext("2d");
  if (!context) return;

  context.clearRect(0, 0, width, height);

  const slot = width / peaks.length;
  const barWidth = Math.max(1, slot * 0.54);
  const middle = height / 2;
  const ceiling = height * 0.44;
  const playedUntil = Math.round(progress * peaks.length);

  for (let index = 0; index < peaks.length; index += 1) {
    const amplitude = Math.max(1, peaks[index] * ceiling);
    const x = index * slot + (slot - barWidth) / 2;
    const played = progress > 0 && index < playedUntil;

    context.fillStyle = played
      ? "rgba(17, 17, 17, 0.88)"
      : "rgba(17, 17, 17, 0.2)";
    context.fillRect(x, middle - amplitude, barWidth, amplitude * 2);
  }
}

export function WaveformCanvas({
  peaks,
  progress = 0,
  height = 64,
  className,
}: {
  peaks: number[];
  progress?: number;
  height?: number;
  className?: string;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const draw = () => {
      paint(canvas, peaks, Math.min(1, Math.max(0, progress)));
    };

    const observer = new ResizeObserver(draw);
    observer.observe(canvas);
    draw();

    return () => observer.disconnect();
  }, [peaks, progress]);

  return (
    <canvas
      ref={canvasRef}
      aria-hidden="true"
      className={cn("block w-full", className)}
      style={{ height }}
    />
  );
}

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}

export function WaveformSeeker({
  peaks,
  progress,
  label,
  onSeek,
  height = 64,
  duration = 0,
  className,
}: {
  peaks: number[];
  progress: number;
  label: string;
  onSeek: (progress: number) => void;
  height?: number;
  duration?: number;
  className?: string;
}) {
  const frameRef = useRef<HTMLDivElement>(null);
  const dragging = useRef(false);
  const [hover, setHover] = useState<number | null>(null);

  function ratioAt(clientX: number) {
    const frame = frameRef.current;
    if (!frame) return null;
    const rect = frame.getBoundingClientRect();
    if (rect.width <= 0) return null;
    return clamp((clientX - rect.left) / rect.width, 0, 1);
  }

  function seekAt(clientX: number) {
    const ratio = ratioAt(clientX);
    if (ratio !== null) onSeek(ratio);
  }

  const current = clamp(progress, 0, 1);
  const preview = duration > 0 ? hover : null;
  const showPreview = preview !== null && height >= 60;

  return (
    <div
      ref={frameRef}
      role="slider"
      tabIndex={0}
      aria-label={`Seek ${label}`}
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(current * 100)}
      aria-valuetext={
        duration > 0
          ? `${formatSeconds(current * duration)} of ${formatSeconds(duration)}`
          : `${Math.round(current * 100)} percent`
      }
      className={cn(
        "relative cursor-crosshair touch-none select-none rounded-[2px] outline-none focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-electric-violet",
        className,
      )}
      onPointerDown={(event) => {
        dragging.current = true;
        try {
          event.currentTarget.setPointerCapture(event.pointerId);
        } catch {
          // Synthetic pointer events do not always have a capturable pointer.
        }
        const ratio = ratioAt(event.clientX);
        setHover(ratio);
        seekAt(event.clientX);
      }}
      onPointerMove={(event) => {
        setHover(ratioAt(event.clientX));
        if (dragging.current) seekAt(event.clientX);
      }}
      onPointerLeave={() => setHover(null)}
      onPointerUp={(event) => {
        dragging.current = false;
        try {
          if (event.currentTarget.hasPointerCapture(event.pointerId)) {
            event.currentTarget.releasePointerCapture(event.pointerId);
          }
        } catch {
          // The pointer may already be released by the browser.
        }
      }}
      onPointerCancel={() => {
        dragging.current = false;
        setHover(null);
      }}
      onKeyDown={(event) => {
        const step = event.shiftKey ? 0.1 : 0.02;

        if (event.key === "ArrowLeft") {
          event.preventDefault();
          onSeek(clamp(current - step, 0, 1));
        } else if (event.key === "ArrowRight") {
          event.preventDefault();
          onSeek(clamp(current + step, 0, 1));
        } else if (event.key === "Home") {
          event.preventDefault();
          onSeek(0);
        } else if (event.key === "End") {
          event.preventDefault();
          onSeek(1);
        }
      }}
    >
      <WaveformCanvas peaks={peaks} progress={current} height={height} />
      {preview !== null ? (
        <span
          aria-hidden="true"
          className="pointer-events-none absolute inset-y-0 w-px bg-ink/30"
          style={{ left: `${preview * 100}%` }}
        />
      ) : null}
      {showPreview && preview !== null ? (
        <span
          aria-hidden="true"
          className="tabular pointer-events-none absolute z-10 border border-hairline bg-white px-1.5 py-0.5 text-[10px] leading-none text-ink"
          style={{
            left: `clamp(30px, ${preview * 100}%, calc(100% - 30px))`,
            top: -22,
            transform: "translateX(-50%)",
          }}
        >
          {formatSeconds(preview * duration)}
        </span>
      ) : null}
      {current > 0 ? (
        <>
          <span
            aria-hidden="true"
            className="pointer-events-none absolute inset-y-0 w-px bg-electric-violet"
            style={{ left: `${current * 100}%` }}
          />
          <span
            aria-hidden="true"
            className="pointer-events-none absolute -top-1 size-1.5 -translate-x-1/2 rotate-45 bg-electric-violet"
            style={{ left: `${current * 100}%` }}
          />
        </>
      ) : null}
    </div>
  );
}

export function WaveformPlaceholder({
  height = 64,
  error = false,
  className,
}: {
  height?: number;
  error?: boolean;
  className?: string;
}) {
  return (
    <div
      aria-hidden="true"
      className={cn("flex w-full items-center", className)}
      style={{ height }}
    >
      <span
        className={cn(
          "w-full border-t border-dashed",
          error ? "border-error/30" : "border-hairline",
        )}
      />
    </div>
  );
}
