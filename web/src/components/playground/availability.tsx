"use client";

import { useQuery } from "@tanstack/react-query";

import { getHealth } from "@/lib/api";
import { cn } from "@/lib/utils";

export function Availability() {
  const health = useQuery({
    queryKey: ["voix", "health"],
    queryFn: getHealth,
    staleTime: 12_000,
    retry: 1,
  });

  const state = health.isPending
    ? "checking"
    : health.isError || !health.data
      ? "unknown"
      : !health.data.ready
        ? "unavailable"
        : health.data.queue.capacity <= 0
          ? "busy"
          : "ready";

  const label =
    state === "ready"
      ? "Available now"
      : state === "busy"
        ? "Busy right now"
        : state === "unavailable"
          ? "Unavailable right now"
          : state === "checking"
            ? "Checking availability"
            : "Availability unknown";

  return (
    <div className="w-full border border-hairline bg-white p-4 sm:w-[268px]">
      <p className="eyebrow">Demo status</p>
      <p
        role="status"
        className="mt-3 flex items-center gap-2 text-body-sm font-medium text-ink"
      >
        <span
          aria-hidden="true"
          className={cn(
            "size-1.5 shrink-0",
            state === "ready"
              ? "bg-success"
              : state === "busy" || state === "unavailable"
                ? "bg-warning"
                : "bg-silver",
          )}
        />
        {label}
      </p>
      <p className="mt-2 text-[11px] leading-relaxed text-graphite">
        Speech is generated live for each run. Nothing is pre-recorded.
      </p>
    </div>
  );
}
