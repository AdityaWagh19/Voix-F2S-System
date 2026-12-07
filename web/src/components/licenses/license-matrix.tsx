import { ArrowUpRight } from "lucide-react";

import { SectionIntro } from "@/components/editorial";
import { Reveal } from "@/components/motion/reveal";
import { Badge } from "@/components/ui/badge";

type LicenseTone = "open" | "restricted";

type LicenseRow = {
  name: string;
  license: string;
  tone: LicenseTone;
  note: string;
  source: string;
  href: string;
};

const groups: Array<{ title: string; rows: LicenseRow[] }> = [
  {
    title: "Core research stack",
    rows: [
      {
        name: "VOIX application code",
        license: "MIT",
        tone: "open",
        note: "API, pipeline, web interface, and tests. The repository license covers code only.",
        source: "LICENSE",
        href: "https://github.com/AdityaWagh19/Voix-F2S-System/blob/main/LICENSE",
      },
      {
        name: "Trained VOIX checkpoints",
        license: "Research-only",
        tone: "restricted",
        note: "CFVN V2, CVAE, StyleAdapter, and the face scaler are VoxCeleb2-derived and excluded from git.",
        source: "Artifact manifest",
        href: "https://github.com/AdityaWagh19/Voix-F2S-System/blob/main/configs/artifacts.yaml",
      },
      {
        name: "VoxCeleb2",
        license: "Restricted",
        tone: "restricted",
        note: "Not redistributed. VGG's CC BY-SA 4.0 metadata license does not grant rights to the underlying videos, faces, or voices.",
        source: "Dataset terms",
        href: "https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox2.html",
      },
      {
        name: "InsightFace buffalo_l",
        license: "Mixed terms",
        tone: "restricted",
        note: "The code is MIT. The pretrained detector, landmark, recognition, and gender/age models are non-commercial research only.",
        source: "InsightFace",
        href: "https://github.com/deepinsight/insightface",
      },
      {
        name: "StyleTTS2",
        license: "Mixed terms",
        tone: "restricted",
        note: "The code is MIT. Pretrained models require listeners to be told the speech is synthesized unless the voice is licensed or the speaker grants permission.",
        source: "StyleTTS2",
        href: "https://github.com/yl4579/StyleTTS2",
      },
    ],
  },
  {
    title: "Supporting models",
    rows: [
      {
        name: "MediaPipe FaceLandmarker",
        license: "Apache-2.0",
        tone: "open",
        note: "The landmark model is Apache-2.0. VOIX uses the 468 canonical points for geometry features.",
        source: "MediaPipe",
        href: "https://github.com/google-ai-edge/mediapipe",
      },
      {
        name: "AudioSeal",
        license: "MIT",
        tone: "open",
        note: "Code and weights are MIT. Watermarking is optional and reported per candidate.",
        source: "AudioSeal",
        href: "https://github.com/facebookresearch/audioseal",
      },
      {
        name: "SpeechBrain ECAPA",
        license: "Apache-2.0",
        tone: "open",
        note: "Evaluation-only speaker recognizer. It never selects, ranks, or conditions synthesis.",
        source: "SpeechBrain",
        href: "https://github.com/speechbrain/speechbrain",
      },
    ],
  },
];

function LicenseBadge({ row }: { row: LicenseRow }) {
  return (
    <Badge
      variant={row.tone === "restricted" ? "warning" : "outline"}
      className="whitespace-nowrap"
    >
      {row.license}
    </Badge>
  );
}

export function LicenseMatrix() {
  return (
    <section className="container-page py-14 lg:py-20">
      <SectionIntro
        index="01"
        label="License matrix"
        title="Every layer has its own terms."
        description={
          <p className="lead text-slate">
            The code is yours to read and adapt. The weights, face data, and
            upstream models each have their own conditions.
          </p>
        }
      />

      <Reveal className="mt-10 border border-mist bg-white">
        <div className="hidden grid-cols-[1.05fr_0.38fr_1fr] gap-6 border-b border-mist bg-ash px-5 py-3 md:grid">
          <span className="eyebrow">Component</span>
          <span className="eyebrow">License</span>
          <span className="eyebrow">Notes and source</span>
        </div>

        {groups.map((group) => (
          <div key={group.title}>
            <div className="border-b border-mist bg-white px-5 py-2.5">
              <p className="text-[11px] font-medium uppercase tracking-[0.08em] text-slate">
                {group.title}
              </p>
            </div>
            {group.rows.map((row) => (
              <div
                key={row.name}
                className="group grid gap-2 border-b border-mist px-5 py-4 transition-colors duration-150 ease-editorial last:border-0 hover:bg-ash/60 md:grid-cols-[1.05fr_0.38fr_1fr] md:items-start md:gap-6"
              >
                <p className="text-body-sm font-medium leading-relaxed text-carbon">
                  {row.name}
                </p>
                <div>
                  <LicenseBadge row={row} />
                </div>
                <div>
                  <p className="text-[12px] leading-relaxed text-slate">
                    {row.note}
                  </p>
                  <a
                    href={row.href}
                    target="_blank"
                    rel="noreferrer"
                    className="mt-1.5 inline-flex items-center gap-1 text-[11px] font-medium text-carbon underline decoration-mist underline-offset-4 hover:decoration-electric-blue"
                  >
                    {row.source}
                    <ArrowUpRight className="size-3" aria-hidden="true" />
                  </a>
                </div>
              </div>
            ))}
          </div>
        ))}
      </Reveal>

      <div className="mt-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-[11px] text-slate">
          <span className="inline-flex items-center gap-1.5">
            <span className="size-1.5 bg-carbon" aria-hidden="true" />
            Permissive license
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="size-1.5 bg-warning" aria-hidden="true" />
            Review required
          </span>
        </div>
        <p className="text-[12px] text-slate">
          Common web libraries are permissively licensed and not listed here.
        </p>
      </div>
    </section>
  );
}
