"use client";

import Link from "next/link";
import { useId } from "react";
import {
  AudioLines,
  Clock3,
  Loader2,
  LockKeyhole,
  ShieldCheck,
  Timer,
} from "lucide-react";

import {
  Alert,
  AlertDescription,
  AlertTitle,
} from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Label } from "@/components/ui/label";
import { SessionStat } from "@/components/playground/session-card";
import { healthWarning, queueErrorCopy } from "@/components/playground/copy";
import {
  VoiceField,
  type VoiceFieldMood,
} from "@/components/playground/voice-field";
import { ApiError } from "@/lib/api";
import type { Health, JobStatus, Selection } from "@/lib/types";
import { humanizeCode } from "@/lib/format";
import { cn } from "@/lib/utils";

type HoldReason = "rate_limited" | "queue_full" | null;

function ReadinessNote({
  health,
  pending,
  error,
}: {
  health: Health | undefined;
  pending: boolean;
  error: unknown;
}) {
  if (pending) {
    return (
      <p className="flex items-center gap-2 text-[11px] text-graphite">
        <Loader2 className="size-3 animate-spin" />
        Checking service readiness…
      </p>
    );
  }

  if (error) {
    const apiError = error instanceof ApiError ? error : null;
    return (
      <Alert variant="error">
        <AlertTitle>Readiness check failed.</AlertTitle>
        <AlertDescription>
          {apiError?.message ?? "The service did not respond."} Generate stays
          disabled until the check passes.
        </AlertDescription>
      </Alert>
    );
  }

  if (!health) return null;

  if (!health.ready) {
    const details = [...health.errors, ...health.warnings];
    return (
      <Alert variant="error">
        <AlertTitle>Service not ready.</AlertTitle>
        <AlertDescription>
          {details.length
            ? details.map(healthWarning).join(" · ")
            : "Wait for the readiness checks to pass."}{" "}
          Generate is disabled.
        </AlertDescription>
      </Alert>
    );
  }

  if (health.status === "degraded") {
    return (
      <Alert variant="warning">
        <AlertTitle>Service degraded.</AlertTitle>
        <AlertDescription>
          {health.warnings.length
            ? health.warnings.map(healthWarning).join(" ")
            : "The service reported a warning."}{" "}
          Runs are still allowed.
        </AlertDescription>
      </Alert>
    );
  }

  return null;
}

export function SessionTransport({
  numVoices,
  temperature,
  selection,
  estimatedSeconds,
  progress,
  seedFixed,
  seedValue,
  consent,
  onConsent,
  health,
  healthPending,
  healthError,
  canGenerate,
  gateNote,
  submitError,
  holdSeconds,
  holdReason,
  queueFull,
  submitting,
  active,
  jobStatus,
  discarding,
}: {
  numVoices: number;
  temperature: number;
  selection: Selection;
  estimatedSeconds: number;
  progress: number;
  seedFixed: boolean;
  seedValue: string;
  consent: boolean;
  onConsent: (value: boolean) => void;
  health: Health | undefined;
  healthPending: boolean;
  healthError: unknown;
  canGenerate: boolean;
  gateNote: string | null;
  submitError: ApiError | null;
  holdSeconds: number;
  holdReason: HoldReason;
  queueFull: boolean;
  submitting: boolean;
  active: boolean;
  jobStatus: JobStatus | undefined;
  discarding: boolean;
}) {
  const gateId = useId();
  const queue = health?.queue;
  const hold = holdSeconds > 0;
  const transportState = submitting || active
    ? "Running"
    : canGenerate
      ? "Ready"
      : "Idle";
  const fieldMood: VoiceFieldMood =
    submitting || active
      ? "running"
      : jobStatus === "succeeded"
        ? "done"
        : jobStatus === "failed"
          ? "failed"
          : canGenerate
            ? "ready"
            : "idle";

  const buttonLabel = submitting
    ? "Starting the run…"
    : active
      ? "Run in progress"
      : hold
        ? `Try again in ${holdSeconds} s`
        : jobStatus === "succeeded"
          ? "Generate another set"
          : jobStatus === "failed"
            ? "Try again"
            : `Generate ${numVoices} ${numVoices === 1 ? "take" : "takes"}`;

  const holdCopy = hold
    ? holdReason === "queue_full"
      ? `The queue is full. Generate reopens in ${holdSeconds} s.`
      : `The shared run limit was reached. Generate reopens in ${holdSeconds} s.`
    : null;

  return (
    <section
      id="stage-session"
      aria-labelledby="transport-title"
      className="mt-5 scroll-mt-8 border border-ink bg-white"
    >
      <div className="grid gap-0 lg:grid-cols-[minmax(0,1fr)_340px]">
        <div className="min-w-0 p-5 sm:p-6">
          <div className="flex items-baseline gap-3">
            <span className="tabular text-[11px] font-medium text-electric-violet">
              →
            </span>
            <h2 id="transport-title" className="text-subheading">
              Session transport
            </h2>
            <span className="ml-auto hidden items-center gap-1.5 text-[10px] uppercase tracking-[0.07em] text-graphite sm:flex">
              <span
                aria-hidden="true"
                className={cn(
                  "size-1.5 rounded-full",
                  active
                    ? "animate-pulse bg-electric-violet"
                    : canGenerate
                      ? "bg-success"
                      : "bg-silver",
                )}
              />
              {transportState}
            </span>
          </div>

          <dl className="mt-5 grid grid-cols-2 gap-x-6 gap-y-4 border-y border-hairline py-4 sm:grid-cols-4">
            <SessionStat label="Takes">{numVoices}</SessionStat>
            <SessionStat label="Line">
              {estimatedSeconds ? `≈ ${estimatedSeconds} s` : "—"}
            </SessionStat>
            <SessionStat label="Queue">
              {queue ? (
                <>
                  {queue.queued} waiting
                  <span className="block text-[10px] text-graphite">
                    {queue.capacity} free
                  </span>
                </>
              ) : (
                "—"
              )}
            </SessionStat>
            <SessionStat label="Seed">
              {seedFixed ? seedValue || "—" : "auto"}
            </SessionStat>
          </dl>

          <div className="mt-5">
            <div className="flex items-start gap-3">
              <Checkbox
                id="consent"
                checked={consent}
                onCheckedChange={(checked) => onConsent(checked === true)}
                disabled={active || discarding}
                className="mt-0.5"
              />
              <div>
                <Label
                  htmlFor="consent"
                  className="text-body-sm font-medium leading-snug"
                >
                  I have permission to use this face.
                </Label>
                <p className="mt-2 max-w-[620px] text-[11px] leading-relaxed text-graphite">
                  I understand the output is a new synthetic voice: not a
                  recording, not an identity match, and not the real voice of
                  the person shown. I will not use it to impersonate or
                  mislead.{" "}
                  <Link
                    href="/licenses"
                    className="text-ink underline underline-offset-4 hover:text-electric-violet"
                  >
                    Read the limits
                  </Link>
                  .
                </p>
              </div>
            </div>
          </div>

          <div className="mt-5 space-y-3">
            <ReadinessNote
              health={health}
              pending={healthPending}
              error={healthError}
            />

            {submitError ? (
              <Alert
                variant={
                  submitError.code === "rate_limited" ||
                  submitError.code === "queue_full"
                    ? "warning"
                    : "error"
                }
              >
                <AlertTitle>The run was not queued.</AlertTitle>
                <AlertDescription>
                  {queueErrorCopy(submitError.code, submitError.message)}
                  {holdCopy ? (
                    <span className="mt-2 block font-medium">{holdCopy}</span>
                  ) : null}
                  <span className="mt-2 block text-[10px] uppercase tracking-[0.07em] opacity-70">
                    {humanizeCode(submitError.code)}
                  </span>
                </AlertDescription>
              </Alert>
            ) : null}

            {!submitError && holdCopy ? (
              <p className="flex items-start gap-2 border-l-2 border-warning pl-3 text-[11px] leading-relaxed text-warning">
                <Timer className="mt-0.5 size-3.5 shrink-0" />
                {holdCopy}
              </p>
            ) : null}

            {!submitError && !hold && queueFull ? (
              <p className="flex items-start gap-2 border-l-2 border-warning pl-3 text-[11px] leading-relaxed text-warning">
                <Timer className="mt-0.5 size-3.5 shrink-0" />
                The synthesis queue is full. Generate reopens when a slot frees
                up.
              </p>
            ) : null}
          </div>

          <p
            id={gateId}
            className="mt-4 flex items-start gap-2 text-[11px] leading-relaxed text-graphite"
          >
            <Clock3 className="mt-0.5 size-3.5 shrink-0" />
            {gateNote ??
              (hold
                ? "Generate unlocks when the retry window ends."
                : "Ready when you are. The face is deleted after the attempt.")}
          </p>
        </div>

        <div className="border-t border-hairline bg-linen/45 lg:border-l lg:border-t-0">
          <VoiceField
            takes={numVoices}
            temperature={temperature}
            selection={selection}
            mood={fieldMood}
            progress={progress}
            wide={false}
            title="Session field"
            className="h-[224px] border-b border-hairline sm:h-[248px]"
          />

          <div className="p-5 sm:p-6">
            <div>
              <p className="eyebrow">Run</p>
              <p className="mt-3 text-body-sm leading-relaxed text-iron">
                One async job at a time. The field is a live sketch of the
                selected direction, not audio.
              </p>

              <Button
                type="submit"
                size="lg"
                className="mt-5 w-full"
                disabled={!canGenerate}
                aria-describedby={gateId}
              >
                {submitting || active ? (
                  <Loader2 className="animate-spin" />
                ) : hold ? (
                  <Timer />
                ) : (
                  <AudioLines />
                )}
                {buttonLabel}
              </Button>

              <p className="mt-3 text-[10px] leading-relaxed text-graphite">
                Runs share a rate-limited server key. If the limit is hit, the
                button shows the server&apos;s retry window. No automatic retry.
              </p>
            </div>

            <div className="mt-6 space-y-3 border-t border-hairline pt-4 text-[11px] leading-relaxed text-graphite">
              <p className="flex items-start gap-2">
                <LockKeyhole className="mt-0.5 size-3.5 shrink-0" />
                The API key stays on this server. The browser never sees it.
              </p>
              <p className="flex items-start gap-2">
                <ShieldCheck className="mt-0.5 size-3.5 shrink-0" />
                Audio expires after one hour. Discard a run when you are done.
              </p>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
