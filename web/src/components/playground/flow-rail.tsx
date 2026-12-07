"use client";

import { Check } from "lucide-react";

import { cn } from "@/lib/utils";

const STEPS = ["Face", "Line", "Voices", "Listen"] as const;

export function FlowRail({
  current,
  complete,
  onSelect,
}: {
  current: number;
  complete: boolean[];
  onSelect?: (step: number) => void;
}) {
  return (
    <nav aria-label="Progress" className="border-y border-hairline">
      <ol className="grid grid-cols-4">
        {STEPS.map((label, index) => {
          const step = index + 1;
          const active = step === current;
          const done = complete[index] && !active;
          const canVisit = Boolean(onSelect) && step < current;
          const content = (
            <>
              <span className="flex min-w-0 items-center gap-2">
                <span
                  aria-hidden="true"
                  className={cn(
                    "flex size-5 shrink-0 items-center justify-center border text-[9px] font-medium transition-colors duration-300",
                    done || active
                      ? "border-electric-violet bg-electric-violet text-white"
                      : "border-hairline bg-white text-graphite",
                  )}
                >
                  {done ? (
                    <Check className="size-3" />
                  ) : (
                    String(step).padStart(2, "0")
                  )}
                </span>
                <span
                  className={cn(
                    "truncate text-[9px] font-medium uppercase tracking-[0.07em] transition-colors sm:text-[10px]",
                    active ? "text-ink" : done ? "text-iron" : "text-graphite",
                  )}
                >
                  {label}
                </span>
              </span>
              <span
                aria-hidden="true"
                className={cn(
                  "mt-2 block h-px origin-left transition-transform duration-500",
                  active || done
                    ? "scale-x-100 bg-electric-violet"
                    : "scale-x-0 bg-hairline",
                )}
              />
            </>
          );

          return (
            <li key={label} className="min-w-0">
              {canVisit ? (
                <button
                  type="button"
                  onClick={() => onSelect?.(step)}
                  aria-current={active ? "step" : undefined}
                  className="flex w-full flex-col px-2.5 py-3 text-left outline-none transition-colors hover:bg-linen/60 focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-electric-violet sm:px-4"
                >
                  {content}
                </button>
              ) : (
                <div
                  aria-current={active ? "step" : undefined}
                  className="flex flex-col px-2.5 py-3 sm:px-4"
                >
                  {content}
                </div>
              )}
            </li>
          );
        })}
      </ol>
    </nav>
  );
}
