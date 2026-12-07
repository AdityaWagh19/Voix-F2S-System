"use client";

import { useState, type PointerEvent as ReactPointerEvent } from "react";
import { AudioWaveform } from "lucide-react";

const BAR_COUNT = 48;

function textSeed(text: string) {
  let seed = 2166136261;

  for (let index = 0; index < text.length; index += 1) {
    seed ^= text.charCodeAt(index);
    seed = Math.imul(seed, 16777619);
  }

  return seed >>> 0;
}

function barValues(text: string) {
  const seed = textSeed(text);
  const hasText = Boolean(text.trim());

  return Array.from({ length: BAR_COUNT }, (_, index) => {
    if (!hasText) return 0.05;

    const noise = Math.sin((index + 1) * 12.9898 + seed * 0.0001) * 43758.5453;
    const fraction = noise - Math.floor(noise);
    const envelope =
      0.34 +
      0.66 * Math.pow(Math.sin((Math.PI * index) / (BAR_COUNT - 1)), 0.55);

    return Math.max(0.05, Math.min(1, (0.16 + fraction * 0.84) * envelope));
  });
}

export function LineSignal({
  text,
  maxChars,
}: {
  text: string;
  maxChars: number;
}) {
  const [hover, setHover] = useState<number | null>(null);
  const values = barValues(text);
  const cursor = maxChars > 0 ? Math.min(1, text.length / maxChars) : 0;

  function onPointerMove(event: ReactPointerEvent<HTMLDivElement>) {
    const rect = event.currentTarget.getBoundingClientRect();
    if (rect.width <= 0) return;
    setHover(
      Math.min(
        1,
        Math.max(0, (event.clientX - rect.left) / rect.width),
      ),
    );
  }

  return (
    <div className="mt-4 border-t border-hairline pt-3">
      <div className="flex items-center justify-between gap-3 text-[9px] font-medium uppercase tracking-[0.08em] text-graphite">
        <span className="inline-flex items-center gap-1.5">
          <AudioWaveform className="size-3 text-electric-violet" />
          Line signal
        </span>
        <span className="text-smoke">
          {hover !== null && text.trim()
            ? `Preview ${Math.round(hover * text.length)} / ${text.length} chars`
            : "Visual only"}
        </span>
      </div>

      <div
        aria-hidden="true"
        onPointerMove={onPointerMove}
        onPointerLeave={() => setHover(null)}
        className="relative mt-2 flex h-10 cursor-crosshair items-center gap-px overflow-hidden border-b border-hairline pb-1"
      >
        <span className="absolute inset-x-0 top-1/2 h-px bg-hairline" />
        {values.map((value, index) => {
          const position = index / (BAR_COUNT - 1);
          const near =
            hover !== null && Math.abs(position - hover) < 4 / BAR_COUNT;

          return (
            <span
              key={index}
              className={
                near
                  ? "signal-bar relative flex-1 bg-electric-violet transition-[height,background-color] duration-300 ease-editorial"
                  : "signal-bar relative flex-1 bg-ink/30 transition-[height,background-color] duration-500 ease-editorial"
              }
              style={{
                height: `${Math.round(value * 100)}%`,
                animationDelay: `${index * 37}ms`,
              }}
            />
          );
        })}
        {text ? (
          <span
            className="absolute inset-y-0 w-px bg-electric-violet/70 transition-[left] duration-300 ease-editorial"
            style={{ left: `calc(${cursor * 100}% - 1px)` }}
          />
        ) : null}
        {hover !== null && text.trim() ? (
          <>
            <span
              className="pointer-events-none absolute inset-y-0 w-px bg-ink/35"
              style={{ left: `${hover * 100}%` }}
            />
            <span
              className="pointer-events-none absolute -top-1 size-1.5 -translate-x-1/2 rotate-45 bg-ink/55"
              style={{ left: `${hover * 100}%` }}
            />
          </>
        ) : null}
      </div>
    </div>
  );
}
