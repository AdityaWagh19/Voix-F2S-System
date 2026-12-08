"use client";

import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Loader2, RotateCcw, ShieldCheck } from "lucide-react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { toast } from "sonner";

import { type FaceSelection } from "@/components/playground/face-drop";
import { FaceStep } from "@/components/playground/face-step";
import { FlowRail } from "@/components/playground/flow-rail";
import { LineStep } from "@/components/playground/line-step";
import { runErrorMessage } from "@/components/playground/copy";
import { RunStatus } from "@/components/playground/run-status";
import { TakeRoom } from "@/components/playground/take-room";
import {
  type Gate,
  type PresetKey,
  type VoiceMode,
  type VoicePreset,
  VoiceStep,
} from "@/components/playground/voice-step";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import {
  ApiError,
  createJob,
  deleteJob,
  getCapabilities,
  getHealth,
  getJob,
} from "@/lib/api";
import type {
  Capabilities,
  Health,
  Job,
  ModePreset,
  Selection,
} from "@/lib/types";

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
      num_voices: clamp(
        5,
        caps.candidate_count.min,
        caps.candidate_count.max,
      ),
      selection: normalizeSelection("diverse", caps.selection),
    },
    caps,
  );

  return [
    {
      key: "stable",
      name: "One clear read",
      blurb: "A single take. The simplest way to hear the result.",
      values: stable,
      isDefault: defaultKey === "stable",
    },
    {
      key: "explore",
      name: "Three directions",
      blurb: "Three takes with a little more room to vary.",
      values: explore,
      isDefault: defaultKey === "explore",
    },
    {
      key: "wide",
      name: "Wider search",
      blurb: "More takes across a wider range. It takes a little longer.",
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

  if (capabilities.isPending) return <WorkbenchSkeleton />;

  if (!capabilities.data) {
    return (
      <ServiceUnavailable
        retrying={capabilities.isFetching}
        onRetry={() => {
          void capabilities.refetch();
          void health.refetch();
        }}
      />
    );
  }

  return (
    <WorkbenchForm
      caps={capabilities.data}
      health={health.data}
      healthPending={health.isPending}
      healthError={health.error}
      onRetryHealth={() => {
        void health.refetch();
        void capabilities.refetch();
      }}
    />
  );
}

function WorkbenchForm({
  caps,
  health,
  healthPending,
  healthError,
  onRetryHealth,
}: {
  caps: Capabilities;
  health: Health | undefined;
  healthPending: boolean;
  healthError: unknown;
  onRetryHealth: () => void;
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

  const [step, setStep] = useState(1);
  const [visited, setVisited] = useState<number[]>([1]);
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
  const rootRef = useRef<HTMLDivElement>(null);
  const reduce = useReducedMotion();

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
    if (jobStatus !== "succeeded") return;
    window.requestAnimationFrame(() =>
      rootRef.current?.scrollIntoView({ block: "start" }),
    );
  }, [jobStatus]);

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

  function scrollToWorkbench() {
    window.requestAnimationFrame(() =>
      rootRef.current?.scrollIntoView({ block: "start" }),
    );
  }

  function goTo(next: number) {
    setStep(next);
    setVisited((current) =>
      current.includes(next) ? current : [...current, next],
    );
    scrollToWorkbench();
  }

  function clearJob() {
    if (jobId) {
      queryClient.removeQueries({ queryKey: ["voix", "job", jobId] });
    }
    setJobId(null);
    setRunScript("");
    setSubmitError(null);
    void queryClient.invalidateQueries({ queryKey: ["voix", "health"] });
  }

  function applyPreset(key: PresetKey) {
    const preset = presets.find((candidate) => candidate.key === key);
    if (!preset) return;

    setMode(key);
    setNumVoices(preset.values.num_voices);
    setTemperature(preset.values.temperature);
    setSelection(preset.values.selection);
  }

  function resetInputs() {
    setFace(null);
    setText(DEFAULT_TEXT);
    setConsent(false);
    setSubmitError(null);
    setHold(null);
    setSeedFixed(false);
    setSeedValue("");
    setWatermark(
      caps.watermark.available
        ? caps.watermark.default || caps.watermark.required
        : false,
    );
    if (defaultKey) applyPreset(defaultKey);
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
    const next = clamp(value, caps.temperature.min, caps.temperature.max);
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
      scrollToWorkbench();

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
  });

  function discardAndGo(next: number, reset: boolean) {
    if (!jobId) {
      if (reset) resetInputs();
      goTo(next);
      return;
    }

    discard.mutate(jobId, {
      onSuccess: () => {
        clearJob();
        if (reset) resetInputs();
        goTo(next);
        toast.success("Audio discarded.");
      },
      onError: (error) => {
        const apiError = toApiError(error);
        if (apiError.code === "job_not_found") {
          clearJob();
          if (reset) resetInputs();
          goTo(next);
          return;
        }
        toast.error("The audio could not be deleted just now. Try again.");
      },
    });
  }

  function abandonJob(next: number) {
    const id = jobId;
    clearJob();
    if (id) void deleteJob(id).catch(() => undefined);
    goTo(next);
  }

  const submitting = create.isPending;
  const active =
    submitting ||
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

  const canGenerate = Boolean(
    face &&
      text.trim() &&
      consent &&
      health?.ready &&
      !healthError &&
      !active &&
      !holdSeconds &&
      !queueFull &&
      !seedError,
  );

  let gate: Gate;
  if (submitting) {
    gate = {
      tone: "muted",
      text: "Starting the run. This can take a moment.",
    };
  } else if (holdSeconds > 0) {
    gate = {
      tone: "warning",
      text:
        hold?.reason === "queue_full"
          ? `The demo is busy. Try again in ${holdSeconds} s.`
          : `You have made several runs recently. Try again in ${holdSeconds} s.`,
    };
  } else if (healthPending) {
    gate = { tone: "muted", text: "Checking that the demo is available." };
  } else if (healthError) {
    gate = {
      tone: "error",
      text: "The demo cannot reach the server right now.",
      retry: onRetryHealth,
    };
  } else if (!health) {
    gate = { tone: "muted", text: "Checking that the demo is available." };
  } else if (!health.ready) {
    gate = {
      tone: "warning",
      text: "The demo is unavailable right now. Generate becomes available when it is ready.",
    };
  } else if (queueFull) {
    gate = {
      tone: "warning",
      text: "The demo is busy right now. Try again in a moment.",
    };
  } else if (!consent) {
    gate = {
      tone: "muted",
      text: "Confirm the permission note to generate.",
    };
  } else {
    gate = {
      tone: "ready",
      text: "Ready to generate. The image is deleted after the attempt.",
    };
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

  const complete = [
    visited.includes(1) && Boolean(face),
    visited.includes(2) && Boolean(text.trim()),
    visited.includes(3) && Boolean(jobId),
    jobStatus === "succeeded",
  ];
  const currentStep = jobId ? 4 : step;

  return (
    <div ref={rootRef} className="scroll-mt-8">
      <FlowRail
        current={currentStep}
        complete={complete}
        onSelect={jobId || active ? undefined : goTo}
      />

      <AnimatePresence mode="wait" initial={false}>
        <motion.div
          key={
            jobId
              ? `job-${jobId}-${
                  jobStatus === "succeeded"
                    ? "done"
                    : jobStatus === "failed"
                      ? "failed"
                      : "run"
                }`
              : `step-${step}`
          }
          initial={
            reduce === false
              ? { opacity: 0, y: 16, scale: 0.995, filter: "blur(8px)" }
              : false
          }
          animate={{ opacity: 1, y: 0, scale: 1, filter: "blur(0px)" }}
          exit={
            reduce === false
              ? { opacity: 0, y: -10, scale: 0.995, filter: "blur(8px)" }
              : undefined
          }
          transition={
            reduce
              ? { duration: 0 }
              : { duration: 0.34, ease: [0.16, 1, 0.3, 1] }
          }
        >
        {jobId ? (
        jobQuery.isPending ? (
          <StartingRun />
        ) : jobQuery.isError ? (
          <RunUnavailable onReset={() => abandonJob(3)} />
        ) : job ? (
          job.status === "succeeded" && job.result ? (
            <div className="mt-6">
              <TakeRoom
                key={job.job_id}
                job={job}
                script={runScript}
                onAnother={() => discardAndGo(3, false)}
                onStartOver={() => discardAndGo(1, true)}
                discarding={discard.isPending}
              />
            </div>
          ) : job.status === "failed" ? (
            <RunFailure
              job={job}
              onRetry={() => abandonJob(3)}
              onStartOver={() => {
                abandonJob(1);
                resetInputs();
              }}
            />
          ) : (
            <RunStatus
              job={job}
              cancelling={discard.isPending}
              onCancel={() => discardAndGo(3, false)}
            />
          )
        ) : (
          <StartingRun />
        )
      ) : step === 1 ? (
        <FaceStep
          face={face}
          limits={caps.upload}
          onChange={(next) => {
            setFace(next);
            setConsent(false);
          }}
          onContinue={() => goTo(2)}
        />
      ) : step === 2 ? (
        <LineStep
          text={text}
          maxChars={caps.text.max_chars}
          onChange={setText}
          onBack={() => goTo(1)}
          onContinue={() => goTo(3)}
        />
      ) : face ? (
        <VoiceStep
          caps={caps}
          presets={presets}
          mode={mode}
          defaultKey={defaultKey}
          face={face}
          text={text}
          estimatedSeconds={estimatedSeconds}
          numVoices={numVoices}
          temperature={temperature}
          selection={selection}
          watermark={watermark}
          seedFixed={seedFixed}
          seedValue={seedValue}
          seedError={seedError}
          consent={consent}
          disabled={active}
          submitting={submitting}
          canGenerate={canGenerate}
          gate={gate}
          submitError={submitError}
          onConsent={setConsent}
          onPreset={applyPreset}
          onCandidates={changeCandidates}
          onTemperature={changeTemperature}
          onSelection={changeSelection}
          onWatermark={setWatermark}
          onSeedFixed={changeSeedFixed}
          onSeedValue={setSeedValue}
          onBack={() => goTo(2)}
          onEditFace={() => goTo(1)}
          onEditLine={() => goTo(2)}
          onSubmit={submit}
        />
        ) : null}
        </motion.div>
      </AnimatePresence>
    </div>
  );
}

function StartingRun() {
  return (
    <section className="mt-6 border border-mist bg-white p-6 sm:p-8">
      <p className="eyebrow">Creating takes</p>
      <p
        role="status"
        className="mt-4 flex items-center gap-2 text-body-sm text-slate"
      >
        <Loader2 className="size-4 animate-spin" />
        Preparing your run
      </p>
    </section>
  );
}

function RunFailure({
  job,
  onRetry,
  onStartOver,
}: {
  job: Job;
  onRetry: () => void;
  onStartOver: () => void;
}) {
  return (
    <section
      role="alert"
      className="mt-6 border border-error/25 bg-error/5 p-6 sm:p-8"
    >
      <p className="eyebrow text-error">Run stopped</p>
      <h2 className="display-md mt-4">The run stopped early.</h2>
      <p className="mt-3 max-w-[560px] text-body leading-relaxed text-slate">
        {runErrorMessage(job.error?.code)}
      </p>
      <div className="mt-6 flex flex-wrap gap-2">
        <Button type="button" onClick={onRetry}>
          <RotateCcw />
          Try again
        </Button>
        <Button type="button" variant="ghost" onClick={onStartOver}>
          Start over
        </Button>
      </div>
    </section>
  );
}

function RunUnavailable({ onReset }: { onReset: () => void }) {
  return (
    <section className="mt-6 border border-mist bg-white p-6 sm:p-8">
      <p className="eyebrow">Run unavailable</p>
      <h2 className="display-md mt-4">We lost track of this run.</h2>
      <p className="mt-3 max-w-[560px] text-body leading-relaxed text-slate">
        It may have expired or the connection dropped. Your face and line are
        still here, so you can try again.
      </p>
      <Button type="button" className="mt-6" onClick={onReset}>
        <RotateCcw />
        Try another direction
      </Button>
    </section>
  );
}

function ServiceUnavailable({
  retrying,
  onRetry,
}: {
  retrying: boolean;
  onRetry: () => void;
}) {
  return (
    <section className="mt-6 border border-mist bg-white p-6 sm:p-10">
      <p className="eyebrow">Demo unavailable</p>
      <h2 className="display-md mt-5">The demo is offline right now.</h2>
      <p className="mt-4 max-w-[560px] text-body leading-relaxed text-slate">
        It may be starting up or briefly unavailable. Try again in a moment.
      </p>
      <Button
        type="button"
        variant="outline"
        className="mt-7"
        onClick={onRetry}
        disabled={retrying}
      >
        {retrying ? <Loader2 className="animate-spin" /> : <RotateCcw />}
        Try again
      </Button>
      <p className="mt-6 flex items-center gap-2 border-t border-mist pt-4 text-[11px] text-slate">
        <ShieldCheck className="size-3.5" aria-hidden="true" />
        Every voice in this demo is synthetic. Nothing is pre-recorded.
      </p>
    </section>
  );
}

function WorkbenchSkeleton() {
  return (
    <div>
      <div className="border-y border-mist py-3">
        <div className="grid grid-cols-4 gap-4">
          {[0, 1, 2, 3].map((item) => (
            <Skeleton key={item} className="h-5 w-full" />
          ))}
        </div>
      </div>
      <div className="mt-6 border border-mist bg-white">
        <div className="grid lg:grid-cols-[minmax(0,0.78fr)_minmax(0,1.22fr)]">
          <div className="border-b border-mist p-6 sm:p-8 lg:border-b-0 lg:border-r">
            <Skeleton className="h-3 w-16" />
            <Skeleton className="mt-6 h-10 w-52" />
            <Skeleton className="mt-5 h-20 w-full" />
          </div>
          <div className="p-6 sm:p-8">
            <Skeleton className="h-56 w-full" />
          </div>
        </div>
      </div>
    </div>
  );
}
