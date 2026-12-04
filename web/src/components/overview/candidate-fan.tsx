import { ArrowDown, ArrowRight } from "lucide-react";

import { FaceMesh } from "@/components/face-mesh";
import { WaveBars } from "@/components/wave-bars";

const candidates = [
  { f0: "164 Hz", seed: 2 },
  { f0: "191 Hz", seed: 5 },
  { f0: "223 Hz", seed: 8 },
];

export function CandidateFan() {
  return (
    <div
      className="reveal-up mt-12 border border-hairline bg-linen p-4 sm:p-6 lg:mt-16 lg:p-8"
      style={{ animationDelay: "280ms" }}
    >
      <div className="grid items-stretch gap-5 lg:grid-cols-[0.9fr_0.2fr_1.35fr] lg:gap-6">
        <div className="paper-panel relative aspect-square overflow-hidden p-4">
          <div className="absolute inset-4">
            <FaceMesh className="h-full w-full" />
          </div>
          <div
            aria-hidden="true"
            className="scan-line absolute inset-x-4 h-px bg-electric-violet"
          />
          <div className="absolute inset-4 flex flex-col justify-between">
            <div className="flex items-start justify-between gap-2">
              <span className="font-mono text-[10px] uppercase tracking-[1.2px] text-graphite">
                Input / face
              </span>
              <span className="size-1.5 bg-electric-violet" aria-hidden="true" />
            </div>
            <div className="flex items-end justify-between gap-2">
              <span className="font-mono text-[10px] uppercase tracking-[1.2px] text-graphite">
                FaceFeatureV2
              </span>
              <span className="font-mono text-[10px] tracking-[0.8px] text-graphite">
                e_f ∈ R¹⁹²
              </span>
            </div>
          </div>
        </div>

        <div className="flex flex-row items-center justify-center gap-3 lg:flex-col">
          <span className="font-mono text-[10px] uppercase tracking-[1.2px] text-graphite">
            1 → 3
          </span>
          <ArrowRight className="hidden size-4 text-graphite lg:block" />
          <ArrowDown className="size-4 text-graphite lg:hidden" />
          <span className="font-mono text-[10px] uppercase tracking-[1.2px] text-graphite">
            sample
          </span>
        </div>

        <div className="flex flex-col gap-2">
          {candidates.map((candidate, index) => (
            <div
              key={candidate.f0}
              className="flex min-h-16 items-center gap-3 border border-hairline bg-white px-3 py-2 sm:px-4"
            >
              <span className="font-mono text-[10px] tracking-[1px] text-graphite">
                0{index + 1}
              </span>
              <WaveBars
                seed={candidate.seed}
                className="h-8 flex-1 overflow-hidden"
              />
              <span className="hidden font-mono text-[10px] tracking-[0.8px] text-graphite sm:inline">
                {candidate.f0}
              </span>
            </div>
          ))}
        </div>
      </div>

      <div className="mt-5 flex flex-col gap-2 border-t border-hairline pt-4 sm:flex-row sm:items-center sm:justify-between">
        <p className="font-mono text-[10px] uppercase leading-relaxed tracking-[1.2px] text-graphite">
          Illustrative sampling · not a human identity match
        </p>
        <p className="font-mono text-[10px] uppercase tracking-[1.2px] text-graphite">
          24 kHz WAV
        </p>
      </div>
    </div>
  );
}
