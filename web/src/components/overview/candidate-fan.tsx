"use client";

import dynamic from "next/dynamic";
import { useState } from "react";
import {
  ArrowDown,
  ArrowRight,
  AudioLines,
  Move3d,
  ScanFace,
} from "lucide-react";
import { useReducedMotion } from "motion/react";

import { FaceMesh } from "@/components/face-mesh";
import { cn } from "@/lib/utils";

const VoiceField = dynamic(
  () => import("@/components/voice-field").then((module) => module.VoiceField),
  {
    ssr: false,
    loading: () => <VoiceFieldFallback />,
  },
);

const candidates = [
  { label: "Voice 01", f0: "164 Hz", tone: "Lower" },
  { label: "Voice 02", f0: "191 Hz", tone: "Mid" },
  { label: "Voice 03", f0: "223 Hz", tone: "Higher" },
];

function VoiceFieldFallback() {
  return (
    <div className="flex h-full w-full items-center justify-center">
      <svg
        viewBox="0 0 420 320"
        fill="none"
        className="h-full w-full"
        aria-hidden="true"
      >
        <line
          x1="210"
          y1="78"
          x2="210"
          y2="248"
          stroke="var(--color-hairline)"
        />
        <g
          stroke="var(--color-smoke)"
          strokeWidth="1"
          strokeLinecap="round"
          strokeDasharray="0.5 7"
        >
          <ellipse cx="210" cy="232" rx="72" ry="15" />
          <ellipse cx="210" cy="152" rx="108" ry="23" />
          <ellipse cx="210" cy="102" rx="132" ry="28" />
        </g>
        <ellipse
          cx="210"
          cy="192"
          rx="90"
          ry="19"
          stroke="var(--color-electric-violet)"
          strokeWidth="1.5"
          strokeLinecap="round"
          strokeDasharray="0.5 6"
        />
      </svg>
    </div>
  );
}

export function CandidateFan() {
  const [active, setActive] = useState<number | null>(null);
  const reduce = useReducedMotion();

  return (
    <div
      className="reveal-up mt-12 border border-hairline bg-linen p-4 sm:p-6 lg:mt-16 lg:p-8"
      style={{ animationDelay: "280ms" }}
    >
      <div className="grid items-stretch gap-4 lg:grid-cols-[0.82fr_0.18fr_1.5fr] lg:gap-6">
        <div className="group relative min-h-[400px] overflow-hidden border border-hairline bg-white p-4">
          <div className="absolute inset-4">
            <FaceMesh className="h-full w-full" />
          </div>
          <div
            aria-hidden="true"
            className="scan-line absolute inset-x-4 h-px bg-electric-violet/80"
          />
          <div className="pointer-events-none absolute inset-4 flex flex-col justify-between">
            <div className="flex items-start justify-between gap-3">
              <div>
                <p className="eyebrow">Face input</p>
                <p className="mt-1 text-[12px] text-graphite">One image</p>
              </div>
              <ScanFace className="size-4 text-graphite" aria-hidden="true" />
            </div>
            <div className="flex items-end justify-between gap-3">
              <div>
                <p className="text-[12px] text-graphite">468 landmarks</p>
                <p className="mt-0.5 text-[11px] text-smoke">
                  32 normalized ratios
                </p>
              </div>
              <span className="flex items-center gap-1.5 text-[10px] font-medium uppercase tracking-[0.06em] text-graphite">
                <span
                  className="size-1.5 bg-electric-violet"
                  aria-hidden="true"
                />
                Geometry
              </span>
            </div>
          </div>
        </div>

        <div className="flex items-center justify-center gap-3 py-1 lg:flex-col">
          <span className="eyebrow">One face</span>
          <ArrowRight
            className="hidden size-4 text-graphite lg:block"
            aria-hidden="true"
          />
          <ArrowDown
            className="size-4 text-graphite lg:hidden"
            aria-hidden="true"
          />
          <span className="eyebrow">A range</span>
        </div>

        <div className="flex min-h-[460px] flex-col overflow-hidden border border-hairline bg-white">
          <div className="relative min-h-[340px] flex-1 overflow-hidden">
            <div className="absolute inset-0">
              <VoiceField active={active} animate={!reduce} />
            </div>
            <div className="pointer-events-none absolute inset-x-0 top-0 flex items-start justify-between gap-3 p-4">
              <div>
                <p className="eyebrow">Synthetic voice field</p>
                <p className="mt-1 text-[12px] text-graphite">
                  Three candidates from one face
                </p>
              </div>
              <span className="inline-flex items-center gap-1.5 text-[11px] font-medium text-graphite">
                <Move3d className="size-3.5" aria-hidden="true" />
                <span className="hidden sm:inline">Move to explore</span>
                <span className="sm:hidden">Drag</span>
              </span>
            </div>
          </div>

          <div className="grid grid-cols-3 gap-px border-t border-hairline bg-hairline">
            {candidates.map((candidate, index) => (
              <button
                key={candidate.label}
                type="button"
                aria-pressed={active === index}
                onPointerEnter={() => setActive(index)}
                onPointerLeave={() => setActive(null)}
                onFocus={() => setActive(index)}
                onBlur={() => setActive(null)}
                onClick={() =>
                  setActive((current) => (current === index ? null : index))
                }
                className={cn(
                  "group bg-white p-3 text-left transition-colors duration-150 hover:bg-linen focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-electric-violet sm:p-4",
                  active === index ? "bg-linen" : "",
                )}
              >
                <span className="flex items-center justify-between gap-2">
                  <span className="text-[11px] font-medium tabular text-graphite">
                    0{index + 1}
                  </span>
                  <AudioLines
                    className={cn(
                      "size-3.5 transition-colors",
                      active === index
                        ? "text-electric-violet"
                        : "text-graphite",
                    )}
                    aria-hidden="true"
                  />
                </span>
                <span className="mt-3 block text-[13px] font-medium text-ink">
                  {candidate.label}
                </span>
                <span className="mt-1 block text-[11px] text-graphite">
                  {candidate.f0} · {candidate.tone}
                </span>
              </button>
            ))}
          </div>
        </div>
      </div>

      <div className="mt-5 flex flex-col gap-2 border-t border-hairline pt-4 sm:flex-row sm:items-center sm:justify-between">
        <p className="text-[12px] leading-relaxed text-graphite">
          Illustrative visual. Geometry only — no identity match.
        </p>
        <p className="text-[12px] text-graphite">24 kHz WAV</p>
      </div>
    </div>
  );
}
