"use client";

import { Loader2, X } from "lucide-react";

import { Button } from "@/components/ui/button";
import { VoiceField } from "@/components/playground/voice-field";
import type { Job } from "@/lib/types";
import { cn } from "@/lib/utils";

export function RunStatus({
  job,
  cancelling,
  onCancel,
}: {
  job: Job;
  cancelling: boolean;
  onCancel: () => void;
}) {
  const total = job.progress.total ?? job.request.num_voices;
  const current = Math.min(job.progress.current ?? 0, total);
  const finalizing = job.progress.stage === "finalizing";
  const queued = job.status === "queued";
  const percent =
    total > 0 ? (finalizing ? 100 : Math.round((current / total) * 100)) : 0;

  const status = queued
    ? "The demo is getting your run ready."
    : finalizing
      ? "Finishing the audio."
      : current > 0
        ? `${current} of ${total} ${total === 1 ? "take" : "takes"} ready.`
        : "Preparing the voices.";

  return (
    <section
      aria-labelledby="run-status-title"
      className="mt-6 border border-hairline bg-white"
    >
      <div className="grid lg:grid-cols-[minmax(0,1fr)_320px]">
        <div className="min-w-0 p-6 sm:p-8">
          <p className="eyebrow">Creating takes</p>
          <h2 id="run-status-title" className="display-md mt-5">
            Working on it.
          </h2>
          <p
            role="status"
            aria-live="polite"
            className="mt-4 text-body leading-relaxed text-iron"
          >
            This usually takes a few seconds. Keep this tab open and the takes
            will appear here when the run finishes.
          </p>

          <div className="mt-7">
            <div
              className="h-[3px] w-full overflow-hidden bg-hairline"
              role="progressbar"
              aria-label="Run progress"
              aria-valuemin={0}
              aria-valuemax={100}
              aria-valuenow={percent}
            >
              <div
                className={cn(
                  "h-full bg-electric-violet transition-[width] duration-700 ease-editorial",
                  queued && "animate-pulse",
                )}
                style={{ width: `${Math.max(percent, queued ? 8 : 2)}%` }}
              />
            </div>
            <div className="mt-2 flex flex-wrap items-baseline justify-between gap-2 text-[11px] text-graphite">
              <span>{status}</span>
              <span className="tabular">{percent}%</span>
            </div>
          </div>

          <div className="mt-7 border-t border-hairline pt-5">
            <p className="eyebrow">Your takes</p>
            <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-5">
              {Array.from({ length: total }).map((_, index) => {
                const done = index < current;
                return (
                  <div
                    key={index}
                    className={cn(
                      "border px-3 py-3 transition-colors",
                      done
                        ? "border-electric-violet/40 bg-linen/60"
                        : "border-hairline bg-white",
                    )}
                  >
                    <p className="tabular text-[10px] font-medium uppercase tracking-[0.07em] text-graphite">
                      Take {String(index + 1).padStart(2, "0")}
                    </p>
                    <p
                      className={cn(
                        "mt-1.5 text-[11px]",
                        done ? "text-ink" : "text-smoke",
                      )}
                    >
                      {done ? "Ready" : "Waiting"}
                    </p>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        <div className="border-t border-hairline bg-linen/45 lg:border-l lg:border-t-0">
          <VoiceField
            takes={total}
            temperature={job.request.temperature}
            selection={
              job.request.selection === "diverse" ? "diverse" : "independent"
            }
            mood="running"
            progress={percent / 100}
            title="Voice field"
            className="h-[240px] lg:h-full lg:min-h-[320px]"
          />
        </div>
      </div>

      <div className="flex flex-col gap-3 border-t border-hairline px-6 py-4 sm:flex-row sm:items-center sm:justify-between sm:px-8">
        <p className="text-[11px] leading-relaxed text-graphite">
          You can cancel while the demo is working. Nothing is kept from a
          cancelled run.
        </p>
        <Button
          type="button"
          variant="outline"
          size="sm"
          onClick={onCancel}
          disabled={cancelling}
        >
          {cancelling ? <Loader2 className="animate-spin" /> : <X />}
          Cancel run
        </Button>
      </div>
    </section>
  );
}
