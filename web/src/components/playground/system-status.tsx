"use client";

import { useQuery } from "@tanstack/react-query";

import { getHealth } from "@/lib/api";
import { humanizeCode } from "@/lib/format";
import { cn } from "@/lib/utils";

import { healthWarning } from "./copy";

export function SystemStatus() {
  const { data, isPending, isError } = useQuery({
    queryKey: ["voix", "health"],
    queryFn: getHealth,
    refetchInterval: 12_000,
    retry: 1,
  });

  const state = isPending
    ? "checking"
    : isError || !data
      ? "offline"
      : data.ready
        ? data.status
        : "not_ready";

  const label =
    state === "checking"
      ? "Checking"
      : state === "offline"
        ? "Offline"
        : state === "ready"
          ? "Ready"
          : state === "degraded"
            ? "Degraded"
            : "Not ready";

  const title =
    state === "checking"
      ? "Connecting to the service."
      : state === "offline"
        ? "No synthesis server attached."
        : state === "ready"
          ? "The local service is ready."
          : state === "degraded"
            ? "The service is usable, with warnings."
            : "The service is not ready.";

  const note = isError
    ? "This build does not process faces until a server-side API is connected."
    : data?.errors.length
      ? data.errors.map(humanizeCode).join(" · ")
      : data?.warnings.length
        ? healthWarning(data.warnings[0])
        : null;

  return (
    <div className="w-full max-w-[320px] border border-hairline bg-white p-5">
      <div className="flex items-center justify-between gap-4">
        <p className="eyebrow">Session / live</p>
        <span className="inline-flex items-center gap-1.5 text-[12px] leading-none text-graphite">
          <span
            aria-hidden
            className={cn(
              "size-1.5 rounded-full",
              state === "ready" && "bg-success",
              state === "degraded" && "bg-warning",
              (state === "not_ready" || state === "offline") && "bg-error",
              state === "checking" && "animate-pulse bg-silver",
            )}
          />
          {label}
        </span>
      </div>

      <p className="mt-4 text-subheading leading-snug">{title}</p>

      <dl className="mt-5 space-y-3">
        {[
          [
            "Device",
            data?.device ? data.device.toUpperCase() : "—",
          ],
          [
            "Queue",
            data ? `${data.queue.queued} waiting` : "—",
          ],
          [
            "Free slots",
            data ? String(data.queue.capacity) : "—",
          ],
          [
            "Watermark",
            data ? (data.checks.watermarker ? "AudioSeal" : "Off") : "—",
          ],
        ].map(([term, value]) => (
          <div
            key={term}
            className="flex items-baseline justify-between gap-4 border-b border-hairline pb-3 last:border-0 last:pb-0"
          >
            <dt className="text-[12px] text-graphite">{term}</dt>
            <dd className="tabular text-body-sm text-ink">{value}</dd>
          </div>
        ))}
      </dl>

      {note ? (
        <p className="mt-5 border-l-2 border-electric-violet pl-3 text-[12px] leading-relaxed text-graphite">
          {note}
        </p>
      ) : (
        <p className="mt-5 text-[12px] leading-relaxed text-graphite">
          Jobs run on this machine. Runs share one queue and one rate-limited
          server key.
        </p>
      )}
    </div>
  );
}
