"use client";

import { useRef, useState } from "react";
import { Pause, Play } from "lucide-react";

import { formatSeconds } from "@/lib/format";
import { cn } from "@/lib/utils";

export function CandidatePlayer({
  src,
  label,
  fallbackDuration,
}: {
  src: string;
  label: string;
  fallbackDuration: number;
}) {
  const audioRef = useRef<HTMLAudioElement>(null);
  const [playing, setPlaying] = useState(false);
  const [current, setCurrent] = useState(0);
  const [duration, setDuration] = useState(fallbackDuration);
  const [error, setError] = useState(false);

  const progress = duration > 0 ? Math.min(100, (current / duration) * 100) : 0;

  function toggle() {
    const audio = audioRef.current;
    if (!audio) return;

    if (audio.paused) {
      void audio
        .play()
        .then(() => setError(false))
        .catch(() => setError(true));
    } else {
      audio.pause();
    }
  }

  function seek(value: number) {
    const audio = audioRef.current;
    if (!audio) return;
    audio.currentTime = value;
    setCurrent(value);
  }

  return (
    <div>
      <audio
        ref={audioRef}
        src={src}
        preload="metadata"
        onLoadedMetadata={(event) => {
          if (Number.isFinite(event.currentTarget.duration)) {
            setDuration(event.currentTarget.duration);
          }
        }}
        onTimeUpdate={(event) => setCurrent(event.currentTarget.currentTime)}
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onEnded={() => setPlaying(false)}
        onError={() => {
          setError(true);
          setPlaying(false);
        }}
      />

      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={toggle}
          aria-label={playing ? `Pause ${label}` : `Play ${label}`}
          className={cn(
            "flex size-10 shrink-0 items-center justify-center rounded-[4px] border border-ink transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-electric-violet",
            playing
              ? "bg-ink text-white hover:bg-carbon"
              : "bg-white text-ink hover:bg-linen",
          )}
        >
          {playing ? (
            <Pause className="size-4" />
          ) : (
            <Play className="ml-0.5 size-4" />
          )}
        </button>

        <div className="min-w-0 flex-1">
          <div className="relative h-6">
            <span className="absolute inset-x-0 top-1/2 h-px -translate-y-1/2 bg-hairline" />
            <span
              className="absolute left-0 top-1/2 h-px -translate-y-1/2 bg-ink"
              style={{ width: `${progress}%` }}
            />
            <input
              type="range"
              min={0}
              max={duration || 0.1}
              step={0.01}
              value={Math.min(current, duration || 0)}
              onChange={(event) => seek(Number(event.target.value))}
              disabled={!duration || error}
              aria-label={`Seek ${label}`}
              className="absolute inset-0 m-0 h-6 w-full cursor-pointer appearance-none bg-transparent focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-electric-violet disabled:cursor-not-allowed [&::-moz-range-thumb]:size-3 [&::-moz-range-thumb]:rounded-[4px] [&::-moz-range-thumb]:border-0 [&::-moz-range-thumb]:bg-ink [&::-moz-range-track]:bg-transparent [&::-webkit-slider-runnable-track]:bg-transparent [&::-webkit-slider-thumb]:size-3 [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:rounded-[4px] [&::-webkit-slider-thumb]:bg-ink"
            />
          </div>
          <div className="tabular mt-0.5 flex items-center justify-between text-[11px] leading-none text-graphite">
            <span>{formatSeconds(current)}</span>
            <span>{formatSeconds(duration)}</span>
          </div>
        </div>
      </div>

      {error ? (
        <p role="alert" className="mt-3 text-[12px] leading-relaxed text-error">
          Audio unavailable. The job may have expired or been discarded.
        </p>
      ) : null}
    </div>
  );
}
