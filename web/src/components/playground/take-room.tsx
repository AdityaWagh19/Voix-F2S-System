"use client";

import { useEffect, useRef, useState } from "react";
import {
  Download,
  Loader2,
  Pause,
  Play,
  Repeat2,
  RotateCcw,
  Trash2,
} from "lucide-react";

import { resultNotes } from "@/components/playground/copy";
import {
  WaveformPlaceholder,
  WaveformSeeker,
  useObjectUrl,
  useWaveform,
} from "@/components/playground/waveform";
import { VoiceField } from "@/components/playground/voice-field";
import {
  Alert,
  AlertDescription,
  AlertTitle,
} from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { audioUrl } from "@/lib/api";
import { formatSeconds } from "@/lib/format";
import type { Candidate, Job } from "@/lib/types";
import { cn } from "@/lib/utils";

function takeLabel(index: number) {
  return `Take ${String(index).padStart(2, "0")}`;
}

function candidateDuration(job: Job, index: number) {
  return (
    job.result?.candidates.find((candidate) => candidate.index === index)
      ?.duration_seconds ?? 0
  );
}

export function TakeRoom({
  job,
  script,
  onAnother,
  onStartOver,
  discarding,
}: {
  job: Job;
  script: string;
  onAnother: () => void;
  onStartOver: () => void;
  discarding: boolean;
}) {
  const candidates = job.result?.candidates ?? [];
  const first = candidates[0];
  const [activeIndex, setActiveIndex] = useState(first?.index ?? 1);
  const [pinnedA, setPinnedA] = useState<number | null>(null);
  const [pinnedB, setPinnedB] = useState<number | null>(null);
  const [loop, setLoop] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [audioDuration, setAudioDuration] = useState(0);
  const [audioError, setAudioError] = useState(false);
  const headingRef = useRef<HTMLHeadingElement>(null);
  const audioRef = useRef<HTMLAudioElement>(null);
  const wantPlay = useRef(false);
  const pendingSeek = useRef<number | null>(null);

  const active =
    candidates.find((candidate) => candidate.index === activeIndex) ?? first;
  const src = active ? audioUrl(job.job_id, active.index) : null;
  const waveform = useWaveform(src);
  const audioSource = useObjectUrl(src);
  const audioFailed = audioError || audioSource.status === "error";
  const duration =
    audioDuration ||
    waveform.data?.duration ||
    active?.duration_seconds ||
    0;
  const progress = duration > 0 ? Math.min(1, currentTime / duration) : 0;
  const compareReady =
    pinnedA !== null && pinnedB !== null && pinnedA !== pinnedB;

  function audioProgress() {
    const audio = audioRef.current;
    if (!audio || !Number.isFinite(audio.duration) || audio.duration <= 0) {
      return progress;
    }
    return Math.min(1, Math.max(0, audio.currentTime / audio.duration));
  }

  useEffect(() => {
    headingRef.current?.focus({ preventScroll: true });
  }, []);

  function selectTake(index: number, autoplay: boolean, seek?: number) {
    if (index === activeIndex) {
      if (seek !== undefined) seekActive(seek);
      if (autoplay) togglePlay();
      return;
    }

    if (audioRef.current && !audioRef.current.paused) {
      audioRef.current.pause();
    }

    wantPlay.current = autoplay;
    pendingSeek.current = seek ?? null;
    setCurrentTime(seek ? seek * candidateDuration(job, index) : 0);
    setAudioDuration(0);
    setAudioError(false);
    setActiveIndex(index);
  }

  function playFailed(error: unknown) {
    wantPlay.current = false;
    setPlaying(false);

    // A blocked autoplay attempt is not a broken file. Leave the transport
    // paused so the listener can press play directly.
    if (error instanceof DOMException && error.name === "NotAllowedError") {
      return;
    }

    setAudioError(true);
  }

  function togglePlay() {
    const audio = audioRef.current;
    if (!audio) return;

    if (audio.paused) {
      wantPlay.current = true;
      void audio.play().catch(playFailed);
    } else {
      wantPlay.current = false;
      audio.pause();
    }
  }

  function seekActive(ratio: number) {
    const audio = audioRef.current;
    const next = Math.min(1, Math.max(0, ratio));

    if (!audio || audio.readyState < 1 || !Number.isFinite(audio.duration)) {
      pendingSeek.current = next;
      setCurrentTime(next * duration);
      return;
    }

    audio.currentTime = next * audio.duration;
    setCurrentTime(next * audio.duration);
  }

  function seekTake(index: number, ratio: number) {
    if (index === activeIndex) {
      seekActive(ratio);
      return;
    }
    selectTake(index, false, ratio);
  }

  function playTake(index: number) {
    if (index === activeIndex) {
      togglePlay();
    } else {
      selectTake(index, true);
    }
  }

  function pin(slot: "A" | "B", index: number) {
    if (slot === "A") {
      setPinnedA(pinnedA === index ? null : index);
      if (pinnedB === index) setPinnedB(null);
    } else {
      setPinnedB(pinnedB === index ? null : index);
      if (pinnedA === index) setPinnedA(null);
    }
  }

  const result = job.result;
  if (!result || !active) return null;

  const notes = resultNotes([
    ...(result.fallback ? [result.fallback] : []),
    ...result.warnings,
  ]);
  const currentLabel = takeLabel(active.index);
  const compare = candidates.length > 1;

  return (
    <section
      id="take-room"
      aria-labelledby="take-room-title"
      className="scroll-mt-8"
    >
      <audio
        ref={audioRef}
        src={audioSource.url ?? undefined}
        preload="auto"
        loop={loop}
        onLoadedMetadata={(event) => {
          const audio = event.currentTarget;
          if (Number.isFinite(audio.duration)) {
            setAudioDuration(audio.duration);
          }
          if (pendingSeek.current !== null) {
            audio.currentTime = pendingSeek.current * audio.duration;
            setCurrentTime(audio.currentTime);
            pendingSeek.current = null;
          }
        }}
        onCanPlay={(event) => {
          if (!wantPlay.current) return;
          wantPlay.current = false;
          void event.currentTarget.play().catch(playFailed);
        }}
        onPlay={() => {
          setPlaying(true);
          setAudioError(false);
        }}
        onPause={() => setPlaying(false)}
        onTimeUpdate={(event) =>
          setCurrentTime(event.currentTarget.currentTime)
        }
        onEnded={() => {
          if (!loop) setPlaying(false);
        }}
        onError={() => {
          wantPlay.current = false;
          setAudioError(true);
          setPlaying(false);
        }}
      />

      <div className="border-b border-hairline pb-6">
        <div className="flex flex-col gap-6 lg:flex-row lg:items-end lg:justify-between">
          <div>
            <p className="eyebrow">Your takes</p>
            <h2
              id="take-room-title"
              ref={headingRef}
              tabIndex={-1}
              className="display-md mt-4 outline-none"
            >
              Listen to your takes.
            </h2>
            <p className="mt-3 max-w-[560px] text-body leading-relaxed text-iron">
              {candidates.length === 1
                ? "This is a new synthetic voice from the face and line you chose."
                : "Each take is a new synthetic voice from the same face and line. Listen to all of them before you choose one."}
            </p>
          </div>

          <p className="flex flex-wrap items-center gap-x-4 gap-y-2 text-[11px] uppercase tracking-[0.06em] text-graphite">
            <span>
              {candidates.length}{" "}
              {candidates.length === 1 ? "take" : "takes"}
            </span>
            <span className="h-3 w-px bg-hairline" aria-hidden="true" />
            <span>WAV downloads</span>
          </p>
        </div>

        {script ? (
          <blockquote className="mt-6 max-w-[820px] border-l-2 border-electric-violet pl-4">
            <p className="eyebrow">The line you used</p>
            <p className="mt-1 text-body-sm leading-relaxed text-iron">
              {script}
            </p>
          </blockquote>
        ) : null}

        {notes.length ? (
          <Alert variant="warning" className="mt-5">
            <AlertTitle>A note about this run</AlertTitle>
            <AlertDescription>
              <ul className="space-y-1">
                {notes.map((note) => (
                  <li key={note}>{note}</li>
                ))}
              </ul>
            </AlertDescription>
          </Alert>
        ) : null}
      </div>

      <VoiceField
        takes={candidates.length}
        temperature={job.request.temperature}
        selection={
          job.request.selection === "diverse" ? "diverse" : "independent"
        }
        mood={
          audioFailed
            ? "failed"
            : waveform.status === "ready"
              ? "done"
              : waveform.status === "error"
                ? "ready"
                : "loading"
        }
        progress={progress}
        peaks={waveform.data?.peaks}
        getProgress={audioProgress}
        live={playing}
        wide
        title="Voice field"
        className="mt-6 h-[190px] border border-hairline sm:h-[210px]"
      />

      <div className="mt-4 border border-hairline bg-white">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline px-5 py-3">
          <div className="flex flex-wrap items-center gap-2">
            <span className="eyebrow">Now playing</span>
            <span className="h-3 w-px bg-hairline" aria-hidden="true" />
            <span className="tabular text-body-sm text-ink">
              {currentLabel} of {candidates.length}
            </span>

            {compareReady ? (
              <div
                role="group"
                aria-label="A/B compare"
                className="ml-1 flex overflow-hidden border border-hairline"
              >
                {(["A", "B"] as const).map((slot) => {
                  const index = slot === "A" ? pinnedA : pinnedB;
                  const selected = activeIndex === index;
                  return (
                    <button
                      key={slot}
                      type="button"
                      aria-pressed={selected}
                      onClick={() => {
                        if (index !== null && index !== activeIndex) {
                          selectTake(index, playing);
                        }
                      }}
                      className={cn(
                        "flex h-8 items-center gap-1.5 px-3 text-[10px] font-medium uppercase tracking-[0.07em] transition-colors focus-visible:z-10 focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-electric-violet",
                        selected
                          ? "bg-ink text-white"
                          : "bg-white text-graphite hover:bg-linen hover:text-ink",
                        slot === "B" && "border-l border-hairline",
                      )}
                    >
                      {slot}
                      <span className="tabular opacity-70">
                        {String(index).padStart(2, "0")}
                      </span>
                    </button>
                  );
                })}
              </div>
            ) : null}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              aria-pressed={loop}
              onClick={() => setLoop((value) => !value)}
              className={cn(
                "inline-flex h-8 items-center gap-1.5 border px-3 text-[10px] font-medium uppercase tracking-[0.07em] transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-electric-violet",
                loop
                  ? "border-ink bg-ink text-white"
                  : "border-hairline bg-white text-graphite hover:border-ink hover:text-ink",
              )}
            >
              <Repeat2 className="size-3" />
              Loop
            </button>

            <a
              href={audioUrl(job.job_id, active.index, true)}
              className="inline-flex h-8 items-center gap-1.5 border border-hairline bg-white px-3 text-[10px] font-medium uppercase tracking-[0.07em] text-graphite transition-colors hover:border-ink hover:text-ink focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-electric-violet"
            >
              <Download className="size-3" />
              Download
            </a>
          </div>
        </div>

        <div className="p-5 sm:p-6">
          <div className="flex items-center gap-3 sm:gap-5">
            <button
              type="button"
              onClick={togglePlay}
              disabled={audioFailed || !audioSource.url}
              aria-label={
                playing ? `Pause ${currentLabel}` : `Play ${currentLabel}`
              }
              className={cn(
                "flex size-12 shrink-0 items-center justify-center rounded-[4px] border border-ink transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-electric-violet disabled:cursor-not-allowed disabled:opacity-40 sm:size-14",
                playing
                  ? "bg-ink text-white hover:bg-carbon"
                  : "bg-white text-ink hover:bg-linen",
              )}
            >
              {playing ? (
                <Pause className="size-5" />
              ) : (
                <Play className="ml-0.5 size-5" />
              )}
            </button>

            <div
              className="min-w-0 flex-1"
              aria-busy={waveform.status === "loading"}
            >
              {waveform.status === "ready" ? (
                <WaveformSeeker
                  peaks={waveform.data?.peaks ?? []}
                  progress={progress}
                  label={currentLabel}
                  onSeek={seekActive}
                  height={92}
                  duration={duration}
                />
              ) : (
                <WaveformPlaceholder
                  height={92}
                  error={waveform.status === "error"}
                />
              )}
              <div className="tabular mt-2 flex items-center justify-between gap-4 text-[11px] text-graphite">
                <span>
                  {waveform.status === "loading"
                    ? "Reading the audio"
                    : waveform.status === "error"
                      ? "Waveform unavailable"
                      : formatSeconds(currentTime)}
                </span>
                <span>{formatSeconds(duration)}</span>
              </div>
            </div>
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-x-6 gap-y-2 border-t border-hairline pt-4 text-[11px] leading-relaxed text-graphite">
            <p>
              {compareReady
                ? `Comparing ${takeLabel(pinnedA as number)} with ${takeLabel(
                    pinnedB as number,
                  )}.`
                : compare
                  ? "Pin A and B on two takes to compare them here."
                  : "Download the WAV if you want to keep this take."}
            </p>
            <p>
              {audioFailed
                ? "The audio did not load."
                : `${active.duration_seconds.toFixed(1)} s`}
            </p>
          </div>

          {audioFailed ? (
            <Alert variant="error" className="mt-4">
              <AlertTitle>Audio unavailable</AlertTitle>
              <AlertDescription>
                The WAV did not load. The run may have expired or the connection
                dropped. Try another direction to create a new set.
              </AlertDescription>
            </Alert>
          ) : null}
        </div>

        <div className="border-t border-hairline">
          <div className="flex items-center justify-between gap-4 px-5 py-3">
            <p className="eyebrow">Takes</p>
            <p className="hidden text-[11px] text-graphite sm:block">
              Click a waveform to seek.
            </p>
          </div>

          <ol className="divide-y divide-hairline border-t border-hairline">
            {candidates.map((candidate) => (
              <TakeRow
                key={candidate.index}
                jobId={job.job_id}
                candidate={candidate}
                active={candidate.index === active.index}
                playing={playing}
                progress={candidate.index === active.index ? progress : 0}
                duration={candidate.duration_seconds}
                currentTime={
                  candidate.index === active.index ? currentTime : 0
                }
                pinnedA={pinnedA === candidate.index}
                pinnedB={pinnedB === candidate.index}
                compare={compare}
                audioError={candidate.index === active.index && audioFailed}
                onPlay={() => playTake(candidate.index)}
                onSeek={(ratio) => seekTake(candidate.index, ratio)}
                onPin={(slot) => pin(slot, candidate.index)}
              />
            ))}
          </ol>
        </div>
      </div>

      <div className="mt-6 flex flex-col gap-4 border-t border-hairline pt-4 sm:flex-row sm:items-center sm:justify-between">
        <p className="max-w-[580px] text-[11px] leading-relaxed text-graphite">
          These takes stay available for one hour. Trying another direction or
          starting over deletes them now.
        </p>
        <div className="flex flex-wrap gap-2">
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={onAnother}
            disabled={discarding}
          >
            {discarding ? <Loader2 className="animate-spin" /> : <RotateCcw />}
            Try another direction
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            onClick={onStartOver}
            disabled={discarding}
          >
            <Trash2 />
            Start over
          </Button>
        </div>
      </div>
    </section>
  );
}

function TakeRow({
  jobId,
  candidate,
  active,
  playing,
  progress,
  duration,
  currentTime,
  pinnedA,
  pinnedB,
  compare,
  audioError,
  onPlay,
  onSeek,
  onPin,
}: {
  jobId: string;
  candidate: Candidate;
  active: boolean;
  playing: boolean;
  progress: number;
  duration: number;
  currentTime: number;
  pinnedA: boolean;
  pinnedB: boolean;
  compare: boolean;
  audioError: boolean;
  onPlay: () => void;
  onSeek: (ratio: number) => void;
  onPin: (slot: "A" | "B") => void;
}) {
  const waveform = useWaveform(audioUrl(jobId, candidate.index));
  const label = takeLabel(candidate.index);

  return (
    <li
      aria-current={active ? "true" : undefined}
      className={cn(
        "relative grid gap-3 px-5 py-4 transition-colors sm:px-6 md:grid-cols-[190px_minmax(0,1fr)_auto] md:items-center md:gap-5",
        active && "bg-linen/55",
      )}
    >
      {active ? (
        <span
          aria-hidden="true"
          className="absolute inset-y-0 left-0 w-[2px] bg-electric-violet"
        />
      ) : null}

      <div className="flex min-w-0 items-center gap-3">
        <button
          type="button"
          onClick={onPlay}
          disabled={audioError}
          aria-label={playing && active ? `Pause ${label}` : `Play ${label}`}
          className={cn(
            "flex size-9 shrink-0 items-center justify-center rounded-[4px] border transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-electric-violet disabled:cursor-not-allowed disabled:opacity-40",
            active && playing
              ? "border-ink bg-ink text-white"
              : "border-hairline bg-white text-ink hover:border-ink hover:bg-linen",
          )}
        >
          {active && playing ? (
            <Pause className="size-3.5" />
          ) : (
            <Play className="ml-0.5 size-3.5" />
          )}
        </button>

        <div className="min-w-0">
          <p
            className={cn(
              "tabular text-[11px] font-medium uppercase tracking-[0.07em]",
              active ? "text-ink" : "text-graphite",
            )}
          >
            {label}
          </p>
          <p className="mt-1 text-[11px] leading-none text-graphite">
            {active ? (playing ? "Playing" : "Selected") : "Ready"}
          </p>
        </div>
      </div>

      <div className="min-w-0">
        {waveform.status === "ready" ? (
          <WaveformSeeker
            peaks={waveform.data?.peaks ?? []}
            progress={active ? progress : 0}
            label={label}
            onSeek={onSeek}
            height={38}
            duration={duration}
          />
        ) : (
          <WaveformPlaceholder
            height={38}
            error={waveform.status === "error"}
          />
        )}
        <div className="tabular mt-1 flex justify-between gap-3 text-[10px] text-graphite">
          <span>
            {waveform.status === "loading"
              ? "Reading"
              : waveform.status === "error"
                ? "Unavailable"
                : active
                  ? formatSeconds(currentTime)
                  : "0:00.0"}
          </span>
          <span>{formatSeconds(duration)}</span>
        </div>
      </div>

      <div className="flex items-center justify-between gap-3 md:justify-end">
        {compare ? (
          <div className="flex items-center gap-1">
            <span className="mr-1 hidden text-[9px] uppercase tracking-[0.07em] text-graphite sm:inline">
              Pin
            </span>
            {(["A", "B"] as const).map((slot) => {
              const pinned = slot === "A" ? pinnedA : pinnedB;
              return (
                <button
                  key={slot}
                  type="button"
                  onClick={() => onPin(slot)}
                  aria-label={`Pin ${label} as ${slot}`}
                  aria-pressed={pinned}
                  className={cn(
                    "flex size-7 items-center justify-center border text-[10px] font-medium transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-electric-violet",
                    pinned
                      ? "border-ink bg-ink text-white"
                      : "border-hairline bg-white text-graphite hover:border-ink hover:text-ink",
                  )}
                >
                  {slot}
                </button>
              );
            })}
          </div>
        ) : null}

        <a
          href={audioUrl(jobId, candidate.index, true)}
          aria-label={`Download ${label} as WAV`}
          className="inline-flex size-7 items-center justify-center border border-hairline bg-white text-graphite transition-colors hover:border-ink hover:text-ink focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-electric-violet"
        >
          <Download className="size-3" />
        </a>
      </div>
    </li>
  );
}
