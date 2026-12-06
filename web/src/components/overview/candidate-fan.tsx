"use client";

import { useState } from "react";
import { AudioLines, Move3d, RotateCcw } from "lucide-react";
import { useReducedMotion } from "motion/react";

import { cn } from "@/lib/utils";
import { FaceVoiceField } from "./face-voice-field";

const candidates = [
  { label: "Voice 01", f0: "≈ 164 Hz", register: "Lower" },
  { label: "Voice 02", f0: "≈ 191 Hz", register: "Mid" },
  { label: "Voice 03", f0: "≈ 223 Hz", register: "Higher" },
];

export function CandidateFan() {
  const [hovered, setHovered] = useState<number | null>(null);
  const [pinned, setPinned] = useState<number | null>(null);
  const reduce = useReducedMotion();
  const active = pinned ?? hovered;

  const togglePinned = (index: number) => {
    if (pinned === index) {
      setPinned(null);
      setHovered(null);
      return;
    }

    setPinned(index);
  };

  return (
    <div
      className="reveal-up mt-12 border border-hairline bg-linen p-3 sm:p-5 lg:mt-16 lg:p-6"
      style={{ animationDelay: "280ms" }}
    >
      <div className="overflow-hidden border border-hairline bg-white">
        <div className="flex items-start justify-between gap-4 border-b border-hairline px-4 py-3 sm:px-5">
          <div>
            <p className="eyebrow">Face input</p>
            <p className="mt-1 text-[12px] text-graphite">468 landmarks</p>
          </div>
          <div className="text-right" aria-live="polite">
            <p className="eyebrow">Voice field</p>
            <p className="mt-1 text-[12px] text-graphite">
              {active !== null
                ? `${candidates[active].label} · ${candidates[active].register}`
                : "Three candidates"}
            </p>
          </div>
        </div>

        <div className="relative h-[340px] sm:h-[400px] lg:h-[440px]">
          <FaceVoiceField active={active} animate={!reduce} />
        </div>

        <div className="flex items-center justify-between gap-4 border-t border-hairline px-4 py-2.5 sm:px-5">
          <span className="inline-flex items-center gap-1.5 text-[11px] text-graphite">
            {active === null ? (
              <>
                <Move3d className="size-3.5" aria-hidden="true" />
                Drag to rotate · Move to scan
              </>
            ) : (
              <>
                <AudioLines className="size-3.5" aria-hidden="true" />
                Synthetic candidate
              </>
            )}
          </span>
          <span className="text-[11px] text-graphite">24 kHz mono</span>
        </div>

        <div className="grid grid-cols-3 gap-px border-t border-hairline bg-hairline">
          {candidates.map((candidate, index) => {
            const isActive = active === index;
            const isPinned = pinned === index;

            return (
              <button
                key={candidate.label}
                type="button"
                aria-pressed={isPinned}
                onPointerEnter={() => setHovered(index)}
                onPointerLeave={() => setHovered(null)}
                onFocus={() => setHovered(index)}
                onBlur={() => setHovered(null)}
                onClick={() => togglePinned(index)}
                className={cn(
                  "group relative bg-white p-3 text-left transition-colors duration-150 hover:bg-linen focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-electric-violet sm:p-4",
                  isActive ? "bg-linen" : "",
                )}
              >
                <span
                  aria-hidden="true"
                  className={cn(
                    "absolute inset-x-0 top-0 h-0.5 transition-opacity duration-150",
                    isActive ? "opacity-100" : "opacity-0",
                    isPinned ? "bg-electric-violet" : "bg-electric-violet/45",
                  )}
                />
                <span className="flex items-center justify-between gap-2">
                  <span
                    className={cn(
                      "text-[11px] font-medium tabular",
                      isActive ? "text-electric-violet" : "text-graphite",
                    )}
                  >
                    0{index + 1}
                  </span>
                  <AudioLines
                    className={cn(
                      "size-3.5 transition-colors",
                      isActive ? "text-electric-violet" : "text-graphite",
                    )}
                    aria-hidden="true"
                  />
                </span>
                <span className="mt-3 block text-[13px] font-medium text-ink">
                  {candidate.label}
                </span>
                <span className="mt-1 block text-[11px] text-graphite">
                  {candidate.f0} · {candidate.register}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      <div className="mt-4 flex flex-col gap-2 border-t border-hairline pt-4 sm:flex-row sm:items-center sm:justify-between">
        <p className="text-[12px] leading-relaxed text-graphite">
          Illustrative visual. Geometry only — no identity match.
        </p>
        {pinned !== null ? (
          <button
            type="button"
            onClick={() => setPinned(null)}
            className="inline-flex items-center gap-1.5 text-[12px] font-medium text-ink underline decoration-silver underline-offset-4 hover:decoration-electric-violet"
          >
            <RotateCcw className="size-3.5" aria-hidden="true" />
            Clear selection
          </button>
        ) : (
          <p className="text-[12px] text-graphite">
            Hover or select a voice to trace its waveform
          </p>
        )}
      </div>
    </div>
  );
}
