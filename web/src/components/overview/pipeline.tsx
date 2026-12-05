import {
  ArrowUpRight,
  AudioWaveform,
  ScanFace,
  Shuffle,
  Volume2,
} from "lucide-react";

import {
  Accordion,
  AccordionContent,
  AccordionItem,
  AccordionTrigger,
} from "@/components/ui/accordion";
import { SectionIntro } from "@/components/editorial";

const steps = [
  {
    icon: ScanFace,
    title: "Read the face",
    body: "The system measures facial geometry and appearance. It does not try to recognize who the person is.",
    tag: "Face geometry",
  },
  {
    icon: AudioWaveform,
    title: "Estimate a voice profile",
    body: "A model maps those measurements to a general voice-identity profile.",
    tag: "Voice profile",
  },
  {
    icon: Shuffle,
    title: "Create a few candidates",
    body: "A sampler generates a small set of related but distinct voice profiles.",
    tag: "Candidate sampler",
  },
  {
    icon: Volume2,
    title: "Generate speech",
    body: "A neural text-to-speech model turns each profile and your text into audio.",
    tag: "Speech synthesis",
  },
];

export function Pipeline() {
  return (
    <section id="how-it-works" className="container-page py-16 lg:py-24">
      <SectionIntro
        index="02"
        label="How it works"
        title={
          <>
            From a face to a few
            <br className="hidden sm:block" /> synthetic voices.
          </>
        }
        description={
          <p className="lead text-iron">
            Four steps, all running on frozen models. The only creative step is
            sampling a small range of voice candidates.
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
                <span className="text-[11px] font-medium tabular text-graphite">
                  0{index + 1}
                </span>
                <Icon
                  className="size-4 text-graphite transition-colors group-hover:text-ink"
                  aria-hidden="true"
                />
              </div>

              <h3 className="mt-8 text-subheading font-medium tracking-[-0.02em]">
                {step.title}
              </h3>
              <p className="mt-3 text-body-sm leading-relaxed text-graphite">
                {step.body}
              </p>
              <p className="mt-6 text-[11px] font-medium uppercase tracking-[0.06em] text-ink">
                {step.tag}
              </p>
            </article>
          );
        })}
      </div>

      <div className="mt-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <p className="text-[12px] leading-relaxed text-graphite">
          Serving checkpoints stay frozen. Only the candidate sampler varies per
          request.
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

      <Accordion type="single" collapsible className="mt-8 border-t border-hairline">
        <AccordionItem value="technical">
          <AccordionTrigger className="text-body-sm font-medium">
            Technical details for researchers
          </AccordionTrigger>
          <AccordionContent>
            <p>
              FaceFeatureV2 fuses MediaPipe FaceMesh landmarks, ArcFace geometry,
              and a soft demographic prior into a 560-D face representation.
              CFVN maps that vector to a 192-D voice-identity embedding. The
              CVAE samples a 128-D latent and decodes it into candidate speaker
              embeddings. A frozen style adapter conditions StyleTTS2, which
              renders 24 kHz mono audio.
            </p>
            <p className="mt-3">
              The CVAE is the only per-request sampling stage. All serving
              checkpoints are frozen.
            </p>
          </AccordionContent>
        </AccordionItem>
      </Accordion>
    </section>
  );
}
