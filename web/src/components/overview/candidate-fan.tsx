"use client";

import { useState } from "react";
import { AudioLines, Move3d, RotateCcw } from "lucide-react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";

import { cn } from "@/lib/utils";
import { FaceVoiceField } from "./face-voice-field";

const candidates = [
  { label: "Voice 01", register: "Lower" },
  { label: "Voice 02", register: "Middle" },
  { label: "Voice 03", register: "Higher" },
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
    <div className="border border-electric-blue bg-electric-blue p-3 text-white sm:p-5 lg:p-6">
      <div className="overflow-hidden border border-mist bg-white">
        <div className="flex items-start justify-between gap-4 border-b border-mist px-4 py-3 sm:px-5">
          <div>
            <p className="eyebrow">Face input</p>
            <p className="mt-1 text-[12px] text-slate">One photo</p>
          </div>
          <div className="text-right" aria-live="polite">
            <p className="eyebrow">Voice field</p>
            <AnimatePresence mode="wait" initial={false}>
              <motion.p
                key={active ?? "none"}
                initial={reduce === false ? { opacity: 0, y: 4 } : false}
                animate={{ opacity: 1, y: 0 }}
                exit={reduce === false ? { opacity: 0, y: -4 } : undefined}
                transition={
                  reduce
                    ? { duration: 0 }
                    : { duration: 0.18, ease: [0.22, 1, 0.36, 1] }
                }
                className="mt-1 text-[12px] text-slate"
              >
                {active !== null
                  ? `${candidates[active].label} · ${candidates[active].register}`
                  : "Three voices"}
              </motion.p>
            </AnimatePresence>
          </div>
        </div>

        <div className="relative h-[340px] sm:h-[400px] lg:h-[440px]">
          <FaceVoiceField active={active} animate={!reduce} />
        </div>

        <div className="flex items-center justify-between gap-4 border-t border-mist px-4 py-2.5 sm:px-5">
          <span className="inline-flex items-center gap-1.5 text-[11px] text-slate">
            {active === null ? (
              <>
                <Move3d className="size-3.5" aria-hidden="true" />
                Drag to rotate. Move to scan.
              </>
            ) : (
              <>
                <AudioLines className="size-3.5" aria-hidden="true" />
                Synthetic candidate
              </>
            )}
          </span>
          <span className="text-[11px] text-slate">Synthetic audio</span>
        </div>

        <div className="grid grid-cols-3 gap-px border-t border-mist bg-mist">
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
                  "group relative bg-white p-3 text-left transition-colors duration-150 hover:bg-ash focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-electric-blue sm:p-4",
                  isActive ? "bg-ash" : "",
                )}
              >
                <span
                  aria-hidden="true"
                  className={cn(
                    "absolute inset-x-0 top-0 h-0.5 transition-opacity duration-150",
                    isActive ? "opacity-100" : "opacity-0",
                    isPinned ? "bg-electric-blue" : "bg-electric-blue/45",
                  )}
                />
                <span className="flex items-center justify-between gap-2">
                  <span
                    className={cn(
                      "text-[11px] font-medium tabular",
                      isActive ? "text-electric-blue" : "text-slate",
                    )}
                  >
                    0{index + 1}
                  </span>
                  <AudioLines
                    className={cn(
                      "size-3.5 transition-[color,transform] duration-300 group-hover:scale-110",
                      isActive ? "text-electric-blue" : "text-slate",
                    )}
                    aria-hidden="true"
                  />
                </span>
                <span className="mt-3 block text-[13px] font-medium text-carbon">
                  {candidate.label}
                </span>
                <span className="mt-1 block text-[11px] text-slate">
                  {candidate.register} register
                </span>
              </button>
            );
          })}
        </div>
      </div>

      <div className="mt-4 flex flex-col gap-2 border-t border-white/25 pt-4 sm:flex-row sm:items-center sm:justify-between">
        <p className="text-[12px] leading-relaxed text-white/80">
          An illustration of the idea, not a real result. No identity match.
        </p>
        {pinned !== null ? (
          <button
            type="button"
            onClick={() => setPinned(null)}
            className="inline-flex items-center gap-1.5 text-[12px] font-medium text-white underline decoration-white/40 underline-offset-4 hover:decoration-white"
          >
            <RotateCcw className="size-3.5" aria-hidden="true" />
            Clear selection
          </button>
        ) : (
          <p className="text-[12px] text-white/70">
            Select a voice to trace its waveform
          </p>
        )}
      </div>
    </div>
  );
}
