"use client";

import { RotateCcw } from "lucide-react";

import { DeskCard } from "@/components/playground/session-card";
import {
  Accordion,
  AccordionContent,
  AccordionItem,
  AccordionTrigger,
} from "@/components/ui/accordion";
import { Badge } from "@/components/ui/badge";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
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
  detail: string;
  values: ModePreset;
  isDefault: boolean;
};

const selectionLabels: Record<Selection, string> = {
  diverse: "Diverse",
  independent: "Independent",
};

function temperatureLabel(value: number) {
  return value <= 0.001 ? "0.00 · deterministic" : value.toFixed(2);
}

export function VoiceSetCard({
  caps,
  presets,
  mode,
  defaultKey,
  numVoices,
  temperature,
  selection,
  watermark,
  seedFixed,
  seedValue,
  seedError,
  disabled,
  onPreset,
  onCandidates,
  onTemperature,
  onSelection,
  onWatermark,
  onSeedFixed,
  onSeedValue,
}: {
  caps: Capabilities;
  presets: VoicePreset[];
  mode: VoiceMode;
  defaultKey: PresetKey | null;
  numVoices: number;
  temperature: number;
  selection: Selection;
  watermark: boolean;
  seedFixed: boolean;
  seedValue: string;
  seedError: string | null;
  disabled: boolean;
  onPreset: (key: PresetKey) => void;
  onCandidates: (value: number) => void;
  onTemperature: (value: number) => void;
  onSelection: (value: Selection) => void;
  onWatermark: (value: boolean) => void;
  onSeedFixed: (value: boolean) => void;
  onSeedValue: (value: string) => void;
}) {
  const counts = Array.from(
    { length: caps.candidate_count.max - caps.candidate_count.min + 1 },
    (_, index) => caps.candidate_count.min + index,
  );
  const allowedSelections = caps.selection.length
    ? caps.selection
    : (["diverse", "independent"] as Selection[]);

  return (
    <DeskCard
      index="03"
      title="Voice set"
      note={
        mode === "custom"
          ? "Custom"
          : (presets.find((preset) => preset.key === mode)?.detail ??
            "Preset")
      }
      action={
        mode === "custom" && defaultKey ? (
          <button
            type="button"
            disabled={disabled}
            onClick={() => onPreset(defaultKey)}
            className="inline-flex items-center gap-1.5 text-[10px] font-medium uppercase tracking-[0.07em] text-electric-violet transition-colors hover:text-ink disabled:cursor-not-allowed disabled:opacity-40"
          >
            <RotateCcw className="size-3" />
            Reset preset
          </button>
        ) : null
      }
    >
      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-[10px] font-medium uppercase tracking-[0.08em] text-graphite">
          Pick a direction
        </p>
        <p className="text-[11px] text-graphite">
          One face, one line, several possible voices.
        </p>
      </div>

      <div className="mt-3 grid gap-2 md:grid-cols-3">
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
                "group flex min-h-[104px] flex-col justify-between border p-4 text-left transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-electric-violet disabled:cursor-not-allowed disabled:opacity-40",
                selected
                  ? "border-ink bg-ink text-white"
                  : "border-hairline bg-white text-ink hover:border-ink hover:bg-linen/50",
              )}
            >
              <div className="flex w-full items-start justify-between gap-3">
                <span className="text-body-sm font-medium">{preset.name}</span>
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

              <div className="mt-5 flex items-end justify-between gap-4">
                <span
                  className={cn(
                    "text-[10px] uppercase leading-relaxed tracking-[0.06em]",
                    selected ? "text-white/65" : "text-graphite",
                  )}
                >
                  {preset.detail}
                </span>
                <span
                  aria-hidden="true"
                  className="flex items-end gap-[3px]"
                >
                  {Array.from({ length: preset.values.num_voices }).map(
                    (_, index) => (
                      <span
                        key={index}
                        className={cn(
                          "w-[3px]",
                          selected ? "bg-white/75" : "bg-electric-violet/75",
                        )}
                        style={{
                          height: `${8 + ((index * 7) % 13)}px`,
                        }}
                      />
                    ),
                  )}
                </span>
              </div>
            </button>
          );
        })}
      </div>

      <Accordion type="single" collapsible className="mt-4">
        <AccordionItem value="advanced" className="border-t border-b-0">
          <AccordionTrigger className="py-4 hover:no-underline">
            <span className="flex flex-col gap-1 text-left">
              <span className="text-body-sm font-medium">
                Advanced settings
              </span>
              <span className="tabular text-[11px] font-normal text-graphite">
                {numVoices} {numVoices === 1 ? "take" : "takes"} · temp{" "}
                {temperatureLabel(temperature)} ·{" "}
                {selectionLabels[selection].toLowerCase()}
                {seedFixed ? ` · seed ${seedValue || "—"}` : " · seed auto"}
              </span>
            </span>
          </AccordionTrigger>

          <AccordionContent className="pb-0 pr-0">
            <div className="grid gap-x-8 gap-y-7 border-t border-hairline pt-6 md:grid-cols-2">
              <div>
                <div className="flex items-baseline justify-between gap-4">
                  <Label className="text-[10px] font-medium uppercase tracking-[0.08em] text-graphite">
                    Candidates
                  </Label>
                  <span className="tabular text-body-sm text-ink">
                    {numVoices}
                  </span>
                </div>
                <div
                  role="group"
                  aria-label="Candidate count"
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
                        "tabular flex size-9 items-center justify-center border text-body-sm transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-electric-violet disabled:cursor-not-allowed disabled:opacity-40",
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
                  Each take uses the same face and line. More takes take longer
                  and use more memory.
                </p>
              </div>

              <div>
                <div className="flex items-baseline justify-between gap-4">
                  <Label className="text-[10px] font-medium uppercase tracking-[0.08em] text-graphite">
                    Temperature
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
                  thumbLabel="Sampling temperature"
                />
                <div className="tabular mt-1 flex justify-between text-[11px] text-graphite">
                  <span>{caps.temperature.min.toFixed(2)}</span>
                  <span>{caps.temperature.max.toFixed(2)}</span>
                </div>
                <p className="mt-2 text-[11px] leading-relaxed text-graphite">
                  Zero is deterministic and limited to one candidate. Higher
                  values sample more widely and can become unstable.
                </p>
              </div>

              <div>
                <Label className="text-[10px] font-medium uppercase tracking-[0.08em] text-graphite">
                  Selection
                </Label>
                <ToggleGroup
                  type="single"
                  value={selection}
                  onValueChange={(value) => {
                    if (!value) return;
                    onSelection(value as Selection);
                  }}
                  disabled={disabled}
                  aria-label="Candidate selection"
                  className="mt-3"
                >
                  {allowedSelections.map((value) => (
                    <ToggleGroupItem key={value} value={value}>
                      {selectionLabels[value]}
                    </ToggleGroupItem>
                  ))}
                </ToggleGroup>
                <p className="mt-2 text-[11px] leading-relaxed text-graphite">
                  Diverse draws a larger pool and spreads the set in
                  speaker-embedding space. It does not guarantee that every take
                  sounds distinct.
                </p>
              </div>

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
                      Auto records the seed that produced the run.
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
                ) : (
                  <p className="mt-3 border border-hairline bg-linen/60 px-3 py-2 text-[11px] leading-relaxed text-graphite">
                    A fresh seed is drawn when you generate. The run details
                    show it so you can reuse it.
                  </p>
                )}
              </div>

              <div className="border-t border-hairline pt-5 md:col-span-2">
                <div className="flex items-start gap-3">
                  <Checkbox
                    id="watermark"
                    checked={watermark}
                    onCheckedChange={(checked) => onWatermark(checked === true)}
                    disabled={
                      disabled ||
                      !caps.watermark.available ||
                      caps.watermark.required
                    }
                    className="mt-0.5"
                  />
                  <div>
                    <Label
                      htmlFor="watermark"
                      className="text-body-sm font-medium"
                    >
                      AudioSeal watermark
                    </Label>
                    <p className="mt-1 text-[11px] leading-relaxed text-graphite">
                      {caps.watermark.available
                        ? caps.watermark.required
                          ? "Required in this deployment."
                          : "Adds a machine-detectable mark to each WAV file."
                        : "Not available in this deployment."}
                    </p>
                  </div>
                  {caps.watermark.available &&
                  (watermark || caps.watermark.required) ? (
                    <Badge variant="muted" className="ml-auto hidden sm:inline-flex">
                      {caps.watermark.required ? "Required" : "On"}
                    </Badge>
                  ) : null}
                </div>
              </div>
            </div>
          </AccordionContent>
        </AccordionItem>
      </Accordion>
    </DeskCard>
  );
}
