import { ArrowUpRight, AudioLines, Fingerprint, ScanFace, Volume2 } from "lucide-react";

import { SectionIntro } from "@/components/editorial";

const steps = [
  {
    icon: ScanFace,
    title: "Face features",
    body: "MediaPipe landmarks and ArcFace geometry are fused into a 560-D face representation.",
    tag: "FaceFeatureV2",
  },
  {
    icon: Fingerprint,
    title: "Voice identity",
    body: "A frozen CFVN projects the face vector into a 192-D voice-identity representation.",
    tag: "CFVN · 560 → 192",
  },
  {
    icon: AudioLines,
    title: "Candidate sampling",
    body: "A conditional VAE samples one or more speaker embeddings around that identity.",
    tag: "CVAE · 192 → 128 → 192",
  },
  {
    icon: Volume2,
    title: "Neural synthesis",
    body: "The style adapter conditions StyleTTS2, which renders 24 kHz mono audio from text.",
    tag: "StyleTTS2 · 24 kHz",
  },
];

export function Pipeline() {
  return (
    <section className="container-page py-16 lg:py-24">
      <SectionIntro
        index="02"
        label="Canonical path"
        title={
          <>
            Four frozen stages.
            <br className="hidden sm:block" /> One sampled voice.
          </>
        }
        description={
          <p className="serif-note text-iron">
            The serving path is the same one exercised by the live API smoke
            test. The CVAE is the only per-request sampling stage.
          </p>
        }
      />

      <div className="mt-12 grid gap-px border border-hairline bg-hairline sm:grid-cols-2 lg:grid-cols-4">
        {steps.map((step, index) => {
          const Icon = step.icon;
          return (
            <article
              key={step.title}
              className="group bg-canvas-cream p-6 transition-colors duration-200 ease-editorial hover:bg-white"
            >
              <div className="flex items-center justify-between">
                <span className="font-mono text-[10px] tracking-[1.2px] text-graphite">
                  0{index + 1}
                </span>
                <Icon
                  className="size-4 text-graphite transition-colors group-hover:text-ink"
                  strokeWidth={1.5}
                  aria-hidden="true"
                />
              </div>

              <h3 className="mt-8 text-subheading font-light tracking-[-0.02em]">
                {step.title}
              </h3>
              <p className="mt-3 text-body-sm leading-relaxed text-graphite">
                {step.body}
              </p>
              <p className="mt-6 font-mono text-[10px] uppercase leading-relaxed tracking-[1.1px] text-ink">
                {step.tag}
              </p>
            </article>
          );
        })}
      </div>

      <div className="mt-4 flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <p className="font-mono text-[10px] uppercase leading-relaxed tracking-[1.1px] text-graphite">
          Serving checkpoints frozen · CVAE is the only per-request sampling
          stage
        </p>
        <a
          href="https://github.com/AdityaWagh19/Voix-F2S-System/blob/main/docs/ARCHITECTURE.md"
          target="_blank"
          rel="noreferrer"
          className="inline-flex items-center gap-1.5 text-body-sm text-iron underline-offset-4 hover:text-ink hover:underline"
        >
          Architecture note
          <ArrowUpRight className="size-3.5" aria-hidden="true" />
        </a>
      </div>
    </section>
  );
}
