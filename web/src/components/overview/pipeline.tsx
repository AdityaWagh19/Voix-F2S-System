import {
  ArrowUpRight,
  AudioWaveform,
  ScanFace,
  Shuffle,
  Volume2,
} from "lucide-react";

import { Stagger, StaggerItem } from "@/components/motion/reveal";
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
    body: "Read the shape and light in the photo without identifying anyone.",
    tag: "Face analysis",
  },
  {
    icon: AudioWaveform,
    title: "Estimate a voice profile",
    body: "Turn those observations into a broad sense of how the voice might sound.",
    tag: "Voice profile",
  },
  {
    icon: Shuffle,
    title: "Sample candidates",
    body: "Create several related voices, each with its own character.",
    tag: "Voice sampling",
  },
  {
    icon: Volume2,
    title: "Generate speech",
    body: "Speak your line in each voice so you can compare them.",
    tag: "Speech",
  },
];

export function Pipeline() {
  return (
    <section id="how-it-works" className="container-page py-14 lg:py-20">
      <SectionIntro
        index="01"
        label="How it works"
        title={
          <>
            From one photo to a small
            <br className="hidden sm:block" /> range of voices.
          </>
        }
        description={
          <p className="lead text-slate">
            Every run follows the same path. No identity lookup happens at any
            stage.
          </p>
        }
      />

      <Stagger className="mt-10 grid gap-px border border-mist bg-mist sm:grid-cols-2 lg:grid-cols-4">
        {steps.map((step, index) => {
          const Icon = step.icon;
          return (
            <StaggerItem
              key={step.title}
              className="group bg-white p-5 transition-colors duration-200 ease-editorial hover:bg-white sm:p-6"
            >
              <article>
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-medium tabular text-slate">
                    0{index + 1}
                  </span>
                  <Icon
                    className="size-4 text-slate transition-[color,transform] duration-300 ease-editorial group-hover:scale-110 group-hover:text-carbon"
                    aria-hidden="true"
                  />
                </div>

                <h3 className="mt-7 text-subheading font-medium tracking-[-0.02em]">
                  {step.title}
                </h3>
                <p className="mt-3 text-body-sm leading-relaxed text-slate">
                  {step.body}
                </p>
                <p className="mt-5 text-[11px] font-medium uppercase tracking-[0.06em] text-carbon">
                  {step.tag}
                </p>
              </article>
            </StaggerItem>
          );
        })}
      </Stagger>

      <div className="mt-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <p className="text-[12px] leading-relaxed text-slate">
          The models stay fixed. Only the voice sampling changes between
          requests.
        </p>
        <a
          href="https://github.com/AdityaWagh19/Voix-F2S-System/blob/main/docs/ARCHITECTURE.md"
          target="_blank"
          rel="noreferrer"
          className="inline-flex items-center gap-1.5 text-body-sm text-slate underline-offset-4 hover:text-carbon hover:underline"
        >
          Read the architecture note
          <ArrowUpRight className="size-3.5" aria-hidden="true" />
        </a>
      </div>

      <Accordion
        type="single"
        collapsible
        className="mt-6 border-t border-mist"
      >
        <AccordionItem value="technical">
          <AccordionTrigger className="text-body-sm font-medium">
            Technical details for researchers
          </AccordionTrigger>
          <AccordionContent>
            <p>
              FaceFeatureV2 fuses MediaPipe FaceMesh landmarks, ArcFace geometry,
              and a soft demographic prior into a 560-D face representation.
              CFVN maps that vector to a 192-D voice-identity embedding.
            </p>
            <p className="mt-3">
              The CVAE samples a 128-D latent and decodes it into candidate
              speaker embeddings. A frozen style adapter conditions StyleTTS2,
              which renders 24 kHz mono audio.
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
