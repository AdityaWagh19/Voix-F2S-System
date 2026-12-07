import { Check } from "lucide-react";

import { cn } from "@/lib/utils";

type Stage = {
  label: string;
  href?: string;
  done: boolean;
};

export function StageRail({
  sourceReady,
  lineReady,
  voiceReady,
  sessionReady,
  takesReady,
}: {
  sourceReady: boolean;
  lineReady: boolean;
  voiceReady: boolean;
  sessionReady: boolean;
  takesReady: boolean;
}) {
  const stages: Stage[] = [
    { label: "Source", href: "#stage-source", done: sourceReady },
    { label: "Line", href: "#stage-line", done: lineReady },
    { label: "Voice", href: "#stage-voice", done: voiceReady },
    { label: "Session", href: "#stage-session", done: sessionReady },
    {
      label: "Takes",
      href: takesReady ? "#take-room" : undefined,
      done: takesReady,
    },
  ];

  return (
    <nav aria-label="Session stages" className="mt-5 border-y border-hairline">
      <ol className="grid grid-cols-5">
        {stages.map((stage, index) => {
          const content = (
            <>
              <span className="flex min-w-0 items-center gap-2">
                <span
                  aria-hidden="true"
                  className={cn(
                    "flex size-5 shrink-0 items-center justify-center border text-[9px] font-medium transition-colors duration-300",
                    stage.done
                      ? "border-electric-violet bg-electric-violet text-white"
                      : "border-hairline bg-white text-graphite",
                  )}
                >
                  {stage.done ? (
                    <Check className="size-3" />
                  ) : (
                    String(index + 1).padStart(2, "0")
                  )}
                </span>
                <span
                  className={cn(
                    "truncate text-[9px] font-medium uppercase tracking-[0.07em] transition-colors sm:text-[10px]",
                    stage.done ? "text-ink" : "text-graphite",
                  )}
                >
                  {stage.label}
                </span>
              </span>
              <span
                aria-hidden="true"
                className={cn(
                  "mt-2 block h-px origin-left transition-transform duration-500",
                  stage.done
                    ? "scale-x-100 bg-electric-violet"
                    : "scale-x-0 bg-hairline",
                )}
              />
            </>
          );

          return (
            <li key={stage.label} className="min-w-0">
              {stage.href ? (
                <a
                  href={stage.href}
                  className="flex flex-col px-2.5 py-3 outline-none transition-colors hover:bg-linen/60 focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-electric-violet sm:px-4"
                >
                  {content}
                </a>
              ) : (
                <div className="flex flex-col px-2.5 py-3 sm:px-4">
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
