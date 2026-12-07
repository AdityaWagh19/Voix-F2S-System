"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import {
  AudioLines,
  ArrowLeft,
  Loader2,
  Pencil,
  RotateCcw,
} from "lucide-react";

import type { FaceSelection } from "@/components/playground/face-drop";
import { PresetGlyph } from "@/components/playground/preset-glyph";
import { StepFrame } from "@/components/playground/step-frame";
import { queueErrorCopy, submitErrorTitle } from "@/components/playground/copy";
import {
  Alert,
  AlertDescription,
  AlertTitle,
} from "@/components/ui/alert";
import {
  Accordion,
  AccordionContent,
  AccordionItem,
  AccordionTrigger,
} from "@/components/ui/accordion";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { ApiError } from "@/lib/api";
import type {
  Capabilities,
  ModePreset,
  Selection,
} from "@/lib/types";
import { cn } from "@/lib/utils";

export type PresetKey = "stable" | "explore" | "wide";
export type VoiceMode = PresetKey | "custom";

export type VoicePreset = {
  key: PresetKey;
  name: string;
  blurb: string;
  values: ModePreset;
  isDefault: boolean;
};

export type Gate = {
  tone: "muted" | "warning" | "error" | "ready";
  text: string;
  retry?: () => void;
};

const selectionLabels: Record<Selection, string> = {
  diverse: "Varied",
  independent: "Independent",
};

function temperatureLabel(value: number) {
  return value <= 0.001 ? "0.00" : value.toFixed(2);
}

function FaceThumb({ file }: { file: File }) {
  const [url, setUrl] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    const reader = new FileReader();

    reader.onload = () => {
      if (active && typeof reader.result === "string") {
        setUrl(reader.result);
      }
    };
    reader.readAsDataURL(file);

    return () => {
      active = false;
      reader.abort();
    };
  }, [file]);

  if (!url) return null;

  return (
    // A local preview does not need the Next image optimizer.
    // eslint-disable-next-line @next/next/no-img-element
    <img
      src={url}
      alt=""
      className="size-14 shrink-0 border border-hairline object-cover"
    />
  );
}

export function VoiceStep({
  caps,
  presets,
  mode,
  defaultKey,
  face,
  text,
  estimatedSeconds,
  numVoices,
  temperature,
  selection,
  watermark,
  seedFixed,
  seedValue,
  seedError,
  consent,
  disabled,
  submitting,
  canGenerate,
  gate,
  submitError,
  onConsent,
  onPreset,
  onCandidates,
  onTemperature,
  onSelection,
  onWatermark,
  onSeedFixed,
  onSeedValue,
  onBack,
  onEditFace,
  onEditLine,
  onSubmit,
}: {
  caps: Capabilities;
  presets: VoicePreset[];
  mode: VoiceMode;
  defaultKey: PresetKey | null;
  face: FaceSelection;
  text: string;
  estimatedSeconds: number;
  numVoices: number;
  temperature: number;
  selection: Selection;
  watermark: boolean;
  seedFixed: boolean;
  seedValue: string;
  seedError: string | null;
  consent: boolean;
  disabled: boolean;
  submitting: boolean;
  canGenerate: boolean;
  gate: Gate;
  submitError: ApiError | null;
  onConsent: (value: boolean) => void;
  onPreset: (key: PresetKey) => void;
  onCandidates: (value: number) => void;
  onTemperature: (value: number) => void;
  onSelection: (value: Selection) => void;
  onWatermark: (value: boolean) => void;
  onSeedFixed: (value: boolean) => void;
  onSeedValue: (value: string) => void;
  onBack: () => void;
  onEditFace: () => void;
  onEditLine: () => void;
  onSubmit: () => void;
}) {
  const counts = Array.from(
    { length: caps.candidate_count.max - caps.candidate_count.min + 1 },
    (_, index) => caps.candidate_count.min + index,
  );
  const allowedSelections = caps.selection.length
    ? caps.selection
    : (["diverse", "independent"] as Selection[]);
  const dot =
    gate.tone === "ready"
      ? "bg-success"
      : gate.tone === "warning"
        ? "bg-warning"
        : gate.tone === "error"
          ? "bg-error"
          : "bg-silver";

  return (
    <form
      onSubmit={(event) => {
        event.preventDefault();
        onSubmit();
      }}
    >
      <StepFrame
        index="03"
        label="Voices"
        title="Choose a direction."
        description="Each take is a new voice that fits the same face. More takes give you more to compare, and take a little longer."
        aside={
          <div className="mt-6 border-t border-hairline pt-5">
            <p className="text-[10px] font-medium uppercase tracking-[0.08em] text-graphite">
              Your run
            </p>

            <div className="mt-4 flex items-start gap-3">
              <FaceThumb file={face.file} />
              <div className="min-w-0 flex-1">
                <p className="text-body-sm font-medium text-ink">Face ready</p>
                <p className="mt-1 truncate text-[11px] text-graphite">
                  {face.file.name}
                </p>
                <button
                  type="button"
                  onClick={onEditFace}
                  className="mt-1.5 inline-flex items-center gap-1 text-[11px] font-medium text-ink underline decoration-silver underline-offset-4 hover:decoration-electric-violet"
                >
                  <Pencil className="size-3" />
                  Change face
                </button>
              </div>
            </div>

            <div className="mt-5 border-t border-hairline pt-4">
              <div className="flex items-start justify-between gap-3">
                <p className="text-[10px] font-medium uppercase tracking-[0.08em] text-graphite">
                  The line
                </p>
                <button
                  type="button"
                  onClick={onEditLine}
                  className="inline-flex items-center gap-1 text-[11px] font-medium text-ink underline decoration-silver underline-offset-4 hover:decoration-electric-violet"
                >
                  <Pencil className="size-3" />
                  Edit
                </button>
              </div>
              <p className="mt-2 line-clamp-3 text-[12px] leading-relaxed text-iron">
                {text}
              </p>
            </div>

            <dl className="mt-5 grid grid-cols-2 gap-4 border-t border-hairline pt-4">
              <div>
                <dt className="text-[10px] uppercase tracking-[0.08em] text-graphite">
                  Takes
                </dt>
                <dd className="tabular mt-1 text-body-sm text-ink">
                  {numVoices}
                </dd>
              </div>
              <div>
                <dt className="text-[10px] uppercase tracking-[0.08em] text-graphite">
                  Speech
                </dt>
                <dd className="tabular mt-1 text-body-sm text-ink">
                  {estimatedSeconds ? `About ${estimatedSeconds} s` : "None"}
                </dd>
              </div>
            </dl>
          </div>
        }
        footer={
          <>
            <Button
              type="button"
              variant="ghost"
              onClick={onBack}
              disabled={disabled}
            >
              <ArrowLeft />
              Back
            </Button>
            <div className="flex flex-col items-stretch gap-3 sm:flex-row sm:items-center">
              <Button
                type="submit"
                size="lg"
                disabled={!canGenerate || submitting || disabled}
              >
                {submitting ? (
                  <Loader2 className="animate-spin" />
                ) : (
                  <AudioLines />
                )}
                {submitting
                  ? "Starting the run"
                  : `Generate ${numVoices} ${numVoices === 1 ? "take" : "takes"}`}
              </Button>
            </div>
          </>
        }
      >
        <div className="flex flex-wrap items-baseline justify-between gap-3">
          <p className="text-[10px] font-medium uppercase tracking-[0.08em] text-graphite">
            Pick a direction
          </p>
          <p className="text-[11px] text-graphite">
            Same face. Same line. A different amount of range.
          </p>
        </div>

        <div className="mt-3 grid gap-2 sm:grid-cols-3">
          {presets.map((preset) => {
            const selected = mode === preset.key;
            return (
              <button
                key={preset.key}
                type="button"
                disabled={disabled}
                onClick={() => onPreset(preset.key)}
                aria-pressed={selected}
                className={cn(
                  "group flex min-h-[160px] flex-col justify-between border p-4 text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-electric-violet disabled:cursor-not-allowed disabled:opacity-40",
                  selected
                    ? "border-ink bg-ink text-white"
                    : "border-hairline bg-white text-ink hover:border-ink hover:bg-linen/50",
                )}
              >
                <div>
                  <div className="flex items-start justify-between gap-2">
                    <span className="text-body-sm font-medium">
                      {preset.name}
                    </span>
                    {preset.isDefault ? (
                      <span
                        className={cn(
                          "border px-1.5 py-1 text-[9px] font-medium uppercase leading-none tracking-[0.07em]",
                          selected
                            ? "border-white/30 text-white/75"
                            : "border-electric-violet/30 text-electric-violet",
                        )}
                      >
                        Default
                      </span>
                    ) : null}
                  </div>
                  <p
                    className={cn(
                      "mt-2 text-[11px] leading-relaxed",
                      selected ? "text-white/70" : "text-graphite",
                    )}
                  >
                    {preset.blurb}
                  </p>
                </div>

                <div className="mt-4 flex items-end justify-between gap-2">
                  <span
                    className={cn(
                      "tabular text-[10px] uppercase tracking-[0.06em]",
                      selected ? "text-white/65" : "text-graphite",
                    )}
                  >
                    {preset.values.num_voices}{" "}
                    {preset.values.num_voices === 1 ? "take" : "takes"}
                  </span>
                  <PresetGlyph
                    takes={preset.values.num_voices}
                    temperature={preset.values.temperature}
                    selection={preset.values.selection}
                    active={selected}
                    className={cn(
                      "h-9 w-16 shrink-0 transition-colors",
                      selected ? "text-white/70" : "text-electric-violet",
                    )}
                  />
                </div>
              </button>
            );
          })}
        </div>

        {mode === "custom" ? (
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border border-hairline bg-linen/60 px-3 py-2">
            <p className="text-[11px] text-graphite">Custom settings</p>
            {defaultKey ? (
              <button
                type="button"
                disabled={disabled}
                onClick={() => onPreset(defaultKey)}
                className="inline-flex items-center gap-1.5 text-[10px] font-medium uppercase tracking-[0.07em] text-electric-violet transition-colors hover:text-ink disabled:cursor-not-allowed disabled:opacity-40"
              >
                <RotateCcw className="size-3" />
                Reset
              </button>
            ) : null}
          </div>
        ) : null}

        <Accordion type="single" collapsible className="mt-4 border-t border-hairline">
          <AccordionItem value="advanced" className="border-b-0">
            <AccordionTrigger className="py-4 hover:no-underline">
              <span className="text-body-sm font-medium">
                Fine-tune the run
              </span>
            </AccordionTrigger>
            <AccordionContent className="pb-0 pr-0">
              <div className="grid gap-x-8 gap-y-7 border-t border-hairline pt-6 md:grid-cols-2">
                <div>
                  <div className="flex items-baseline justify-between gap-4">
                    <Label className="text-[10px] font-medium uppercase tracking-[0.08em] text-graphite">
                      Takes
                    </Label>
                    <span className="tabular text-body-sm text-ink">
                      {numVoices}
                    </span>
                  </div>
                  <div
                    role="group"
                    aria-label="Number of takes"
                    className="mt-3 flex flex-wrap gap-1.5"
                  >
                    {counts.map((count) => (
                      <button
                        key={count}
                        type="button"
                        disabled={disabled}
                        aria-pressed={count === numVoices}
                        onClick={() => onCandidates(count)}
                        className={cn(
                          "tabular flex size-8 items-center justify-center border text-body-sm transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-electric-violet disabled:cursor-not-allowed disabled:opacity-40",
                          count === numVoices
                            ? "border-ink bg-ink text-white"
                            : "border-hairline bg-white text-graphite hover:border-ink hover:text-ink",
                        )}
                      >
                        {count}
                      </button>
                    ))}
                  </div>
                  <p className="mt-2 text-[11px] leading-relaxed text-graphite">
                    More takes take a little longer.
                  </p>
                </div>

                <div>
                  <div className="flex items-baseline justify-between gap-4">
                    <Label className="text-[10px] font-medium uppercase tracking-[0.08em] text-graphite">
                      Variety
                    </Label>
                    <span className="tabular text-body-sm text-ink">
                      {temperatureLabel(temperature)}
                    </span>
                  </div>
                  <Slider
                    className="mt-4"
                    min={caps.temperature.min}
                    max={caps.temperature.max}
                    step={0.05}
                    value={[temperature]}
                    onValueChange={([value]) => onTemperature(value)}
                    disabled={disabled}
                    thumbLabel="Voice variety"
                  />
                  <div className="mt-1 flex justify-between text-[11px] text-graphite">
                    <span>Consistent</span>
                    <span>More varied</span>
                  </div>
                  <p className="mt-2 text-[11px] leading-relaxed text-graphite">
                    Lower keeps the takes close together. Higher spreads them
                    apart, with less predictable results.
                  </p>
                </div>

                {allowedSelections.length > 1 ? (
                  <div>
                    <Label className="text-[10px] font-medium uppercase tracking-[0.08em] text-graphite">
                      How the takes relate
                    </Label>
                    <ToggleGroup
                      type="single"
                      value={selection}
                      onValueChange={(value) => {
                        if (!value) return;
                        onSelection(value as Selection);
                      }}
                      disabled={disabled}
                      aria-label="How the takes relate"
                      className="mt-3"
                    >
                      {allowedSelections.map((value) => (
                        <ToggleGroupItem key={value} value={value}>
                          {selectionLabels[value]}
                        </ToggleGroupItem>
                      ))}
                    </ToggleGroup>
                    <p className="mt-2 text-[11px] leading-relaxed text-graphite">
                      Varied asks for takes that differ. Independent samples
                      each take on its own.
                    </p>
                  </div>
                ) : null}

                <div>
                  <div className="flex flex-wrap items-center justify-between gap-3">
                    <div>
                      <Label
                        htmlFor={seedFixed ? "seed" : undefined}
                        className="text-[10px] font-medium uppercase tracking-[0.08em] text-graphite"
                      >
                        Seed
                      </Label>
                      <p className="mt-1 text-[11px] leading-relaxed text-graphite">
                        Auto draws a new seed each run.
                      </p>
                    </div>
                    <ToggleGroup
                      type="single"
                      value={seedFixed ? "fixed" : "auto"}
                      onValueChange={(value) => {
                        if (value) onSeedFixed(value === "fixed");
                      }}
                      disabled={disabled}
                      aria-label="Seed mode"
                      className="w-[148px]"
                    >
                      <ToggleGroupItem value="auto">Auto</ToggleGroupItem>
                      <ToggleGroupItem value="fixed">Fixed</ToggleGroupItem>
                    </ToggleGroup>
                  </div>
                  {seedFixed ? (
                    <>
                      <Input
                        id="seed"
                        type="number"
                        inputMode="numeric"
                        min={0}
                        max={2 ** 31 - 1}
                        step={1}
                        value={seedValue}
                        disabled={disabled}
                        onChange={(event) =>
                          onSeedValue(event.target.value.replace(/[^\d]/g, ""))
                        }
                        placeholder="e.g. 2048"
                        aria-invalid={Boolean(seedError)}
                        aria-describedby="seed-note"
                        className="tabular mt-3 max-w-[260px]"
                      />
                      <p
                        id="seed-note"
                        className={cn(
                          "mt-2 text-[11px] leading-relaxed",
                          seedError ? "text-error" : "text-graphite",
                        )}
                      >
                        {seedError ??
                          "Reusing a seed repeats the setup, not necessarily the exact waveform."}
                      </p>
                    </>
                  ) : null}
                </div>

                {caps.watermark.available ? (
                  <div className="border-t border-hairline pt-5 md:col-span-2">
                    <div className="flex items-start gap-3">
                      <Checkbox
                        id="watermark"
                        checked={watermark}
                        onCheckedChange={(checked) =>
                          onWatermark(checked === true)
                        }
                        disabled={disabled || caps.watermark.required}
                        className="mt-0.5"
                      />
                      <div>
                        <Label
                          htmlFor="watermark"
                          className="text-body-sm font-medium"
                        >
                          Audio watermark
                        </Label>
                        <p className="mt-1 text-[11px] leading-relaxed text-graphite">
                          {caps.watermark.required
                            ? "Required in this demo. It adds a machine-readable mark that identifies the audio as synthetic."
                            : "Adds a machine-readable mark that identifies the audio as synthetic."}
                        </p>
                      </div>
                    </div>
                  </div>
                ) : null}
              </div>
            </AccordionContent>
          </AccordionItem>
        </Accordion>

        <div className="mt-2 border-t border-hairline pt-5">
          <div className="flex items-start gap-3">
            <Checkbox
              id="consent"
              checked={consent}
              onCheckedChange={(checked) => onConsent(checked === true)}
              disabled={disabled || submitting}
              className="mt-0.5"
            />
            <div>
              <Label
                htmlFor="consent"
                className="text-body-sm font-medium leading-snug"
              >
                I have permission to use this face.
              </Label>
              <p className="mt-2 max-w-[560px] text-[11px] leading-relaxed text-graphite">
                I understand the output is a new synthetic voice. It is not a
                recording or an identity match, and I will not use it to
                impersonate anyone.{" "}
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

        {submitError ? (
          <Alert
            variant={
              submitError.code === "rate_limited" ||
              submitError.code === "queue_full"
                ? "warning"
                : "error"
            }
            className="mt-5"
          >
            <AlertTitle>{submitErrorTitle(submitError.code)}</AlertTitle>
            <AlertDescription>
              {queueErrorCopy(submitError.code)}
            </AlertDescription>
          </Alert>
        ) : null}

        <div
          className="mt-4 flex items-start gap-2 border-t border-hairline pt-4 text-[11px] leading-relaxed text-graphite"
          role="status"
        >
          <span
            aria-hidden="true"
            className={cn("mt-1.5 size-1.5 shrink-0 rounded-full", dot)}
          />
          <p>
            {gate.text}
            {gate.retry ? (
              <>
                {" "}
                <button
                  type="button"
                  onClick={gate.retry}
                  className="font-medium text-ink underline underline-offset-4 hover:text-electric-violet"
                >
                  Try again
                </button>
              </>
            ) : null}
          </p>
        </div>
      </StepFrame>
    </form>
  );
}
