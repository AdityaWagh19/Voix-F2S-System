"use client";

import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  ArrowUpRight,
  ExternalLink,
  Loader2,
  LockKeyhole,
  Trash2,
} from "lucide-react";
import { toast } from "sonner";

import { type FaceSelection } from "@/components/playground/face-drop";
import { ScriptCard } from "@/components/playground/script-card";
import { SessionTransport } from "@/components/playground/session-transport";
import { SourceCard } from "@/components/playground/source-card";
import { StageRail } from "@/components/playground/stage-rail";
import { TakeRoom } from "@/components/playground/take-room";
import {
  type PresetKey,
  type VoiceMode,
  type VoicePreset,
  VoiceSetCard,
} from "@/components/playground/voice-set-card";
import { failureHint, queueErrorCopy } from "@/components/playground/copy";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { Skeleton } from "@/components/ui/skeleton";
import {
  ApiError,
  createJob,
  deleteJob,
  getCapabilities,
  getHealth,
  getJob,
} from "@/lib/api";
import { formatDecimal, humanizeCode } from "@/lib/format";
import type {
  Capabilities,
  Health,
  Job,
  ModePreset,
  Selection,
} from "@/lib/types";
import { cn } from "@/lib/utils";

const DEFAULT_TEXT =
  "The human voice carries identity, emotion, and the rhythm of lived experience.";

type HoldReason = "rate_limited" | "queue_full" | null;

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}

function normalizeSelection(value: string, allowed: Selection[]): Selection {
  const candidate = value as Selection;
  return allowed.includes(candidate) ? candidate : (allowed[0] ?? "diverse");
}

function normalizePreset(
  preset: ModePreset,
  caps: Capabilities,
): ModePreset {
  const temperature = clamp(
    preset.temperature,
    caps.temperature.min,
    caps.temperature.max,
  );
  return {
    temperature,
    num_voices:
      temperature <= 0.001
        ? Math.max(1, caps.candidate_count.min)
        : clamp(
            preset.num_voices,
            caps.candidate_count.min,
            caps.candidate_count.max,
          ),
    selection: normalizeSelection(preset.selection, caps.selection),
  };
}

function presetDetail(preset: ModePreset) {
  const takes = `${preset.num_voices} ${
    preset.num_voices === 1 ? "take" : "takes"
  }`;
  const sampling =
    preset.temperature <= 0.001
      ? "deterministic"
      : `temp ${formatDecimal(preset.temperature, 2)}`;
  return `${takes} · ${sampling} · ${preset.selection}`;
}

function buildPresets(
  caps: Capabilities,
  defaultKey: PresetKey | null,
): VoicePreset[] {
  const stable = normalizePreset(
    caps.modes.stable ?? {
      temperature: caps.temperature.default,
      num_voices: 1,
      selection: normalizeSelection("independent", caps.selection),
    },
    caps,
  );
  const explore = normalizePreset(
    caps.modes.explore ?? {
      temperature: caps.temperature.default,
      num_voices: caps.candidate_count.default,
      selection: normalizeSelection("diverse", caps.selection),
    },
    caps,
  );
  const wide = normalizePreset(
    {
      temperature: clamp(
        Math.max(explore.temperature + 0.55, 1.4),
        caps.temperature.min,
        caps.temperature.max,
      ),
      num_voices: clamp(5, caps.candidate_count.min, caps.candidate_count.max),
      selection: normalizeSelection("diverse", caps.selection),
    },
    caps,
  );

  return [
    {
      key: "stable",
      name: "Single read",
      detail: presetDetail(stable),
      values: stable,
      isDefault: defaultKey === "stable",
    },
    {
      key: "explore",
      name: "Three directions",
      detail: presetDetail(explore),
      values: explore,
      isDefault: defaultKey === "explore",
    },
    {
      key: "wide",
      name: "Wider search",
      detail: presetDetail(wide),
      values: wide,
      isDefault: defaultKey === "wide",
    },
  ];
}

function randomSeed() {
  const value = new Uint32Array(1);
  crypto.getRandomValues(value);
  return value[0] & 0x7fffffff;
}

function toApiError(error: unknown) {
  return error instanceof ApiError
    ? error
    : new ApiError("unknown_error", "An unexpected error occurred.", 0);
}

function estimateSeconds(text: string) {
  const words = text.trim() ? text.trim().split(/\s+/).length : 0;
  if (!words) return 0;
  return Math.max(1, Math.round(words / 2.6));
}

export function Workbench() {
  const capabilities = useQuery({
    queryKey: ["voix", "capabilities"],
    queryFn: getCapabilities,
    staleTime: 60_000,
    retry: 1,
  });

  const health = useQuery({
    queryKey: ["voix", "health"],
    queryFn: getHealth,
    refetchInterval: 12_000,
    retry: 1,
  });

  return (
    <div>
      <SessionBar health={health.data} />

      {capabilities.isPending ? (
        <WorkbenchSkeleton />
      ) : !capabilities.data ? (
        <ServiceUnavailable
          error={capabilities.error}
          retrying={capabilities.isFetching}
          onRetry={() => {
            void capabilities.refetch();
            void health.refetch();
          }}
        />
      ) : (
        <WorkbenchForm
          caps={capabilities.data}
          health={health.data}
          healthPending={health.isPending}
          healthError={health.error}
        />
      )}
    </div>
  );
}

function SessionBar({ health }: { health: Health | undefined }) {
  return (
    <div className="flex flex-col gap-3 border-y border-hairline py-3 sm:flex-row sm:items-center sm:justify-between sm:gap-6">
      <p className="eyebrow">Session / live desk</p>
      <div className="flex flex-wrap gap-x-6 gap-y-1 text-[11px] leading-relaxed text-graphite">
        <span>Face uploads deleted after each attempt</span>
        <span>Audio expires after 1 hour</span>
        <span className="tabular">
          {health
            ? `Queue ${health.queue.queued} waiting · ${health.queue.capacity} free`
            : "Queue checking"}
        </span>
      </div>
    </div>
  );
}

function WorkbenchForm({
  caps,
  health,
  healthPending,
  healthError,
}: {
  caps: Capabilities;
  health: Health | undefined;
  healthPending: boolean;
  healthError: unknown;
}) {
  const queryClient = useQueryClient();
  const defaultKey: PresetKey | null = caps.modes.explore
    ? "explore"
    : caps.modes.stable
      ? "stable"
      : null;
  const presets = buildPresets(caps, defaultKey);
  const initialPreset =
    presets.find((preset) => preset.key === defaultKey)?.values ??
    normalizePreset(
      {
        temperature: caps.temperature.default,
        num_voices: caps.candidate_count.default,
        selection: normalizeSelection("diverse", caps.selection),
      },
      caps,
    );

  const [face, setFace] = useState<FaceSelection | null>(null);
  const [text, setText] = useState(DEFAULT_TEXT);
  const [mode, setMode] = useState<VoiceMode>(defaultKey ?? "custom");
  const [numVoices, setNumVoices] = useState(initialPreset.num_voices);
  const [temperature, setTemperature] = useState(initialPreset.temperature);
  const [selection, setSelection] = useState<Selection>(
    initialPreset.selection,
  );
  const [watermark, setWatermark] = useState(
    caps.watermark.available
      ? caps.watermark.default || caps.watermark.required
      : false,
  );
  const [seedFixed, setSeedFixed] = useState(false);
  const [seedValue, setSeedValue] = useState("");
  const [consent, setConsent] = useState(false);
  const [jobId, setJobId] = useState<string | null>(null);
  const [runScript, setRunScript] = useState("");
  const [submitError, setSubmitError] = useState<ApiError | null>(null);
  const [hold, setHold] = useState<{
    until: number;
    reason: Exclude<HoldReason, null>;
  } | null>(null);
  const [clock, setClock] = useState(() => Date.now());
  const outputRef = useRef<HTMLElement>(null);
  const scrolledJob = useRef<string | null>(null);

  const jobQuery = useQuery({
    queryKey: ["voix", "job", jobId],
    queryFn: () => getJob(jobId as string),
    enabled: Boolean(jobId),
    retry: 1,
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      return status === "succeeded" || status === "failed" ? false : 600;
    },
  });

  const job = jobQuery.data;
  const jobStatus = job?.status;

  useEffect(() => {
    if (jobStatus === "succeeded" || jobStatus === "failed") {
      void queryClient.invalidateQueries({ queryKey: ["voix", "health"] });
    }
  }, [jobStatus, queryClient]);

  useEffect(() => {
    if (!hold) return;

    const interval = window.setInterval(() => setClock(Date.now()), 1000);
    const timeout = window.setTimeout(
      () => setHold(null),
      Math.max(0, hold.until - Date.now()),
    );

    return () => {
      window.clearInterval(interval);
      window.clearTimeout(timeout);
    };
  }, [hold]);

  useEffect(() => {
    const ready = jobQuery.isSuccess || jobQuery.isError;
    if (!jobId || !ready || scrolledJob.current === jobId) return;

    scrolledJob.current = jobId;
    outputRef.current?.scrollIntoView({ block: "start" });
  }, [jobId, jobQuery.isError, jobQuery.isSuccess]);

  function clearJob() {
    if (jobId) {
      queryClient.removeQueries({ queryKey: ["voix", "job", jobId] });
    }
    setJobId(null);
    setRunScript("");
    setSubmitError(null);
    void queryClient.invalidateQueries({ queryKey: ["voix", "health"] });
  }

  const create = useMutation({
    mutationFn: createJob,
    onMutate: () => {
      setSubmitError(null);
      setHold(null);
    },
    onSuccess: (created, variables) => {
      const previous = jobId;
      setJobId(created.job_id);
      setRunScript(variables.text);
      setConsent(false);
      setSubmitError(null);
      setHold(null);

      if (previous) {
        queryClient.removeQueries({ queryKey: ["voix", "job", previous] });
        void deleteJob(previous).catch(() => undefined);
      }

      void queryClient.invalidateQueries({ queryKey: ["voix", "health"] });
    },
    onError: (error) => {
      const apiError = toApiError(error);
      setSubmitError(apiError);

      if (
        (apiError.code === "rate_limited" || apiError.code === "queue_full") &&
        apiError.retryAfter
      ) {
        const now = Date.now();
        setClock(now);
        setHold({
          until: now + apiError.retryAfter * 1000,
          reason: apiError.code,
        });
      }

      if (apiError.code === "queue_full") {
        void queryClient.invalidateQueries({ queryKey: ["voix", "health"] });
      }
    },
  });

  const discard = useMutation({
    mutationFn: deleteJob,
    onSuccess: () => {
      clearJob();
      toast.success("Run discarded.");
    },
    onError: (error) => {
      const apiError = toApiError(error);
      if (apiError.code === "job_not_found") {
        clearJob();
        toast.success("Run cleared.");
        return;
      }
      toast.error(queueErrorCopy(apiError.code, apiError.message));
    },
  });

  const active =
    create.isPending ||
    Boolean(
      jobId &&
        (jobQuery.isPending ||
          jobStatus === "queued" ||
          jobStatus === "running"),
    );

  const seedError =
    seedFixed && seedValue
      ? Number(seedValue) > 2 ** 31 - 1
        ? "Seed must be between 0 and 2147483647."
        : null
      : seedFixed
        ? "Enter a seed between 0 and 2147483647."
        : null;

  const holdSeconds = hold
    ? Math.max(0, Math.ceil((hold.until - clock) / 1000))
    : 0;
  const queueFull = Boolean(health && health.queue.capacity <= 0);
  const estimatedSeconds = estimateSeconds(text);
  const jobProgress =
    job?.progress.total && job.progress.current !== null
      ? clamp(job.progress.current / job.progress.total, 0, 1)
      : 0;

  const canGenerate = Boolean(
    face &&
      text.trim() &&
      consent &&
      health?.ready &&
      !healthError &&
      !active &&
      !discard.isPending &&
      !holdSeconds &&
      !queueFull &&
      !seedError,
  );

  const gateNote = active
    ? "Inputs stay locked until this run finishes or is discarded."
    : holdSeconds > 0
      ? hold?.reason === "queue_full"
        ? `The queue is full. Generate reopens in ${holdSeconds} s.`
        : `The shared run limit was reached. Generate reopens in ${holdSeconds} s.`
      : queueFull
        ? "Generate waits for a free queue slot."
        : !face
          ? "Add a face image to begin."
          : !text.trim()
            ? "Add a line of text to synthesize."
            : seedError
              ? seedError
              : !consent
                ? "Confirm consent before generating."
                : healthError
                  ? "The readiness check failed. Generate stays disabled until it passes."
                  : !health?.ready
                    ? "Generate unlocks when the service is ready."
                    : null;

  function applyPreset(key: PresetKey) {
    const preset = presets.find((candidate) => candidate.key === key);
    if (!preset) return;

    setMode(key);
    setNumVoices(preset.values.num_voices);
    setTemperature(preset.values.temperature);
    setSelection(preset.values.selection);
  }

  function changeCandidates(value: number) {
    const next = clamp(
      Math.round(value),
      caps.candidate_count.min,
      caps.candidate_count.max,
    );
    setMode("custom");
    setNumVoices(next);
    if (next > 1 && temperature <= 0.001) {
      setTemperature(0.1);
    }
  }

  function changeTemperature(value: number) {
    const next = clamp(
      value,
      caps.temperature.min,
      caps.temperature.max,
    );
    setMode("custom");
    setTemperature(next);
    if (next <= 0.001 && numVoices > 1) {
      setNumVoices(1);
    }
  }

  function changeSelection(value: Selection) {
    setMode("custom");
    setSelection(value);
  }

  function changeSeedFixed(value: boolean) {
    setSeedFixed(value);
    if (value && !seedValue) {
      setSeedValue(String(randomSeed()));
    }
  }

  function submit() {
    if (!face || !canGenerate) return;

    create.mutate({
      face: face.file,
      text: text.trim(),
      numVoices,
      temperature,
      selection,
      seed: seedFixed ? Number(seedValue) : randomSeed(),
      watermark,
      consentVersion: caps.consent.version,
    });
  }

  return (
    <div>
      <StageRail
        sourceReady={Boolean(face)}
        lineReady={Boolean(text.trim())}
        voiceReady
        sessionReady={consent || Boolean(jobId)}
        takesReady={jobStatus === "succeeded"}
      />

      <form
        id="session-setup"
        onSubmit={(event) => {
          event.preventDefault();
          submit();
        }}
        className="scroll-mt-6"
      >
        <div className="mt-6 grid gap-5 lg:grid-cols-[minmax(0,0.92fr)_minmax(0,1.08fr)] lg:items-stretch">
          <SourceCard
            face={face}
            limits={caps.upload}
            disabled={active}
            onChange={setFace}
          />
          <ScriptCard
            text={text}
            maxChars={caps.text.max_chars}
            disabled={active}
            onChange={setText}
          />
        </div>

        <div className="mt-5">
          <VoiceSetCard
            caps={caps}
            presets={presets}
            mode={mode}
            defaultKey={defaultKey}
            numVoices={numVoices}
            temperature={temperature}
            selection={selection}
            watermark={watermark}
            seedFixed={seedFixed}
            seedValue={seedValue}
            seedError={seedError}
            disabled={active}
            onPreset={applyPreset}
            onCandidates={changeCandidates}
            onTemperature={changeTemperature}
            onSelection={changeSelection}
            onWatermark={setWatermark}
            onSeedFixed={changeSeedFixed}
            onSeedValue={setSeedValue}
          />
        </div>

        <SessionTransport
          numVoices={numVoices}
          temperature={temperature}
          selection={selection}
          estimatedSeconds={estimatedSeconds}
          progress={jobProgress}
          seedFixed={seedFixed}
          seedValue={seedValue}
          consent={consent}
          onConsent={setConsent}
          health={health}
          healthPending={healthPending}
          healthError={healthError}
          canGenerate={canGenerate}
          gateNote={gateNote}
          submitError={submitError}
          holdSeconds={holdSeconds}
          holdReason={hold?.reason ?? null}
          queueFull={queueFull}
          submitting={create.isPending}
          active={active}
          jobStatus={jobStatus}
          discarding={discard.isPending}
        />
      </form>

      {jobId ? (
        <section
          ref={outputRef}
          className="mt-12 scroll-mt-6 border-t border-hairline pt-8"
        >
          {jobQuery.isPending ? (
            <StartingRun />
          ) : jobQuery.isError ? (
            <RunUnavailable
              onClear={() => discard.mutate(jobId)}
              clearing={discard.isPending}
            />
          ) : job ? (
            job.status === "succeeded" && job.result ? (
              <TakeRoom
                key={job.job_id}
                job={job}
                script={runScript}
                onDiscard={() => discard.mutate(job.job_id)}
                discarding={discard.isPending}
              />
            ) : job.status === "failed" ? (
              <RunFailure
                job={job}
                onDiscard={() => discard.mutate(job.job_id)}
                discarding={discard.isPending}
              />
            ) : (
              <RunProgress
                job={job}
                onDiscard={() => discard.mutate(job.job_id)}
                discarding={discard.isPending}
              />
            )
          ) : null}
        </section>
      ) : null}
    </div>
  );
}

function StartingRun() {
  return (
    <div className="border border-hairline bg-white p-6 sm:p-8">
      <p className="eyebrow">Run / starting</p>
      <p
        role="status"
        className="mt-3 flex items-center gap-2 text-body-sm text-graphite"
      >
        <Loader2 className="size-4 animate-spin" />
        Handing the job to the queue…
      </p>
    </div>
  );
}

function RunProgress({
  job,
  onDiscard,
  discarding,
}: {
  job: Job;
  onDiscard: () => void;
  discarding: boolean;
}) {
  const total = job.progress.total;
  const current = job.progress.current;
  const hasProgress = total !== null && total > 0 && current !== null;
  const percent = hasProgress ? Math.min(100, (current / total) * 100) : 0;
  const rendered =
    job.progress.stage === "finalizing"
      ? job.request.num_voices
      : job.progress.stage === "candidate_ready"
        ? (current ?? 0)
        : 0;

  return (
    <div className="border border-hairline bg-white p-6 sm:p-8">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <p className="eyebrow">Run / {job.status}</p>
          <h2
            role="status"
            aria-live="polite"
            className="mt-3 text-heading-sm"
          >
            {job.progress.message || "Working…"}
          </h2>
          <p className="tabular mt-2 text-body-sm capitalize text-graphite">
            {humanizeCode(job.progress.stage)} · job {job.job_id.slice(0, 8)}
          </p>
        </div>
        <Button
          type="button"
          variant="outline"
          size="sm"
          onClick={onDiscard}
          disabled={discarding}
        >
          {discarding ? <Loader2 className="animate-spin" /> : <Trash2 />}
          Discard run
        </Button>
      </div>

      <div className="mt-6">
        {hasProgress ? (
          <Progress value={percent} label="Job progress" />
        ) : (
          <div
            aria-hidden
            className="h-[2px] w-full overflow-hidden bg-hairline"
          >
            <div className="h-full w-1/4 animate-pulse bg-ink" />
          </div>
        )}
        <div className="mt-2 flex justify-between gap-4 text-[11px] uppercase tracking-[0.06em] text-graphite">
          <span>{humanizeCode(job.progress.stage)}</span>
          {hasProgress ? (
            <span className="tabular">
              {current} / {total}
            </span>
          ) : (
            <span>{job.status === "queued" ? "Queued" : "Running"}</span>
          )}
        </div>
      </div>

      <div className="mt-7 border-t border-hairline pt-5">
        <div className="flex flex-wrap items-baseline justify-between gap-3">
          <p className="eyebrow">Take slots</p>
          <p className="text-[11px] text-graphite">
            Audio unlocks only when the whole job succeeds.
          </p>
        </div>
        <div className="mt-3 grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-5">
          {Array.from({ length: job.request.num_voices }).map((_, index) => {
            const done = index < rendered;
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
                    "mt-2 text-[11px]",
                    done ? "text-ink" : "text-smoke",
                  )}
                >
                  {done ? "processed" : "waiting"}
                </p>
              </div>
            );
          })}
        </div>
      </div>

      <p className="mt-6 max-w-[620px] text-[11px] leading-relaxed text-graphite">
        Keep this tab open. Candidate audio appears in the take room when the
        run finishes. A CUDA run usually takes seconds; a CPU fallback takes
        longer.
      </p>
    </div>
  );
}

function RunFailure({
  job,
  onDiscard,
  discarding,
}: {
  job: Job;
  onDiscard: () => void;
  discarding: boolean;
}) {
  const error = job.error;
  const hint = error ? failureHint(error.code) : null;

  return (
    <div
      role="alert"
      className="border border-error/25 bg-error/5 p-6 sm:p-8"
    >
      <p className="eyebrow text-error">Run / failed</p>
      <h2 className="mt-3 text-heading-sm text-error">
        The run did not finish.
      </h2>
      <p className="mt-3 max-w-[620px] text-body leading-relaxed text-iron">
        {error?.message ?? "The synthesis service returned an unknown error."}
      </p>
      <div className="mt-4 flex flex-wrap items-center gap-3">
        {error ? (
          <span className="border border-error/25 px-2 py-1 text-[11px] uppercase tracking-[0.06em] text-error">
            {humanizeCode(error.code)}
          </span>
        ) : null}
        <span className="tabular text-[11px] text-graphite">
          job {job.job_id.slice(0, 8)}
        </span>
      </div>
      {hint ? (
        <p className="mt-4 border-l-2 border-electric-violet pl-3 text-body-sm leading-relaxed text-graphite">
          {hint}
        </p>
      ) : null}
      <div className="mt-6 flex flex-wrap gap-2">
        <Button type="button" variant="outline" size="sm" asChild>
          <a href="#session-setup">
            <ArrowUpRight />
            Adjust inputs
          </a>
        </Button>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          onClick={onDiscard}
          disabled={discarding}
        >
          {discarding ? <Loader2 className="animate-spin" /> : <Trash2 />}
          Discard run
        </Button>
      </div>
    </div>
  );
}

function RunUnavailable({
  onClear,
  clearing,
}: {
  onClear: () => void;
  clearing: boolean;
}) {
  return (
    <Alert variant="error">
      <AlertTitle>This run could not be read.</AlertTitle>
      <AlertDescription>
        It may have expired, been discarded, or the connection dropped. Clear
        it to start another run.
        <div className="mt-4">
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={onClear}
            disabled={clearing}
            className="border-error/30 text-error hover:bg-white"
          >
            {clearing ? <Loader2 className="animate-spin" /> : null}
            Clear run
          </Button>
        </div>
      </AlertDescription>
    </Alert>
  );
}

function ServiceUnavailable({
  error,
  retrying,
  onRetry,
}: {
  error: unknown;
  retrying: boolean;
  onRetry: () => void;
}) {
  const apiError = error instanceof ApiError ? error : null;

  const reason =
    apiError?.code === "server_misconfigured"
      ? "The frontend server is missing its server-side VOIX_API_KEY."
      : apiError?.code === "api_unreachable"
        ? "The synthesis API is not running or cannot be reached from this server."
        : (apiError?.message ??
          "The synthesis service did not respond to the capability check.");

  return (
    <div className="mt-6 border border-hairline bg-white p-6 sm:p-8 lg:p-10">
      <p className="eyebrow">Service / unavailable</p>
      <h2 className="mt-4 display-md">The live session is offline.</h2>
      <p className="mt-4 max-w-[620px] text-body leading-relaxed text-iron">
        {reason} This playground runs only against a real VOIX API. It never
        runs the model in the browser and never shows simulated output.
      </p>
      <p className="mt-4 max-w-[620px] border-l-2 border-electric-violet pl-4 text-body-sm leading-relaxed text-graphite">
        Generation appears only when a real VOIX API is connected and ready. The
        page never presents pre-recorded or fabricated audio.
      </p>
      {apiError ? (
        <p className="mt-5 text-[11px] uppercase tracking-[0.06em] text-smoke">
          {humanizeCode(apiError.code)}
        </p>
      ) : null}
      <div className="mt-7 flex flex-wrap gap-3">
        <Button
          type="button"
          variant="outline"
          onClick={onRetry}
          disabled={retrying}
        >
          {retrying ? <Loader2 className="animate-spin" /> : null}
          Retry connection
        </Button>
        <Button asChild variant="ghost">
          <a
            href="https://github.com/AdityaWagh19/Voix-F2S-System/blob/main/web/README.md"
            target="_blank"
            rel="noreferrer"
          >
            Operator setup
            <ExternalLink />
          </a>
        </Button>
      </div>
      <p className="mt-6 flex items-center gap-2 text-[11px] text-graphite">
        <LockKeyhole className="size-3.5" />
        API keys stay on the server.
      </p>
    </div>
  );
}

function WorkbenchSkeleton() {
  return (
    <div>
      <div className="mt-6 grid gap-5 lg:grid-cols-[minmax(0,0.92fr)_minmax(0,1.08fr)]">
        {[0, 1].map((item) => (
          <div key={item} className="border border-hairline bg-white p-6">
            <Skeleton className="h-3 w-16" />
            <Skeleton className="mt-4 h-6 w-40" />
            <Skeleton className="mt-6 h-44 w-full" />
          </div>
        ))}
      </div>
      <div className="mt-5 border border-hairline bg-white p-6">
        <Skeleton className="h-3 w-24" />
        <Skeleton className="mt-4 h-8 w-56" />
        <Skeleton className="mt-6 h-28 w-full" />
      </div>
      <div className="mt-5 border border-ink bg-white p-6">
        <Skeleton className="h-3 w-28" />
        <Skeleton className="mt-4 h-24 w-full" />
        <Skeleton className="mt-6 h-11 w-full" />
      </div>
    </div>
  );
}
