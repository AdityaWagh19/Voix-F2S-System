import { ArrowUpRight } from "lucide-react";

import { SectionIntro } from "@/components/editorial";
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
    title: "Research stack",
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
        note: "Not redistributed. VGG publishes metadata under CC BY-SA 4.0, but that does not grant rights to the underlying videos, faces, or voices.",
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
        name: "MediaPipe FaceLandmarker",
        license: "Apache-2.0",
        tone: "open",
        note: "The landmark model is Apache-2.0. VOIX uses the 468 canonical points for geometry features.",
        source: "MediaPipe",
        href: "https://github.com/google-ai-edge/mediapipe",
      },
      {
        name: "StyleTTS2",
        license: "Mixed terms",
        tone: "restricted",
        note: "The code is MIT. The pretrained models require listeners to be told the speech is synthesized unless the voice is licensed or the speaker grants permission.",
        source: "StyleTTS2",
        href: "https://github.com/yl4579/StyleTTS2",
      },
      {
        name: "AudioSeal",
        license: "MIT",
        tone: "open",
        note: "Code and model weights are MIT. Watermarking is optional and reported per candidate.",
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
  {
    title: "Web stack",
    rows: [
      {
        name: "Next.js, React, Tailwind CSS, TanStack Query, Motion, Radix UI",
        license: "MIT",
        tone: "open",
        note: "Web runtime, styling, data fetching, animation, and accessible primitives.",
        source: "package.json",
        href: "https://github.com/AdityaWagh19/Voix-F2S-System/blob/main/web/package.json",
      },
      {
        name: "Lucide",
        license: "ISC",
        tone: "open",
        note: "The single icon set used across the interface.",
        source: "Lucide",
        href: "https://lucide.dev",
      },
      {
        name: "three.js and React Three Fiber",
        license: "MIT",
        tone: "open",
        note: "The interactive voice-field illustration in the Overview hero.",
        source: "three.js",
        href: "https://threejs.org",
      },
      {
        name: "Inter",
        license: "OFL-1.1",
        tone: "open",
        note: "The interface typeface, served locally through next/font.",
        source: "Inter",
        href: "https://rsms.me/inter/",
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
    <section className="container-page py-16 lg:py-24">
      <SectionIntro
        index="02"
        label="License matrix"
        title="Every layer has its own terms."
        description={
          <p className="lead text-iron">
            The code is open. The trained weights, face-derived features, and
            upstream models are not automatically covered by that permission.
          </p>
        }
      />

      <div className="mt-12 border border-hairline bg-white">
        <div className="hidden grid-cols-[1.05fr_0.38fr_1fr] gap-6 border-b border-hairline bg-linen px-5 py-3 md:grid">
          <span className="eyebrow">Component</span>
          <span className="eyebrow">License</span>
          <span className="eyebrow">Notes and source</span>
        </div>

        {groups.map((group) => (
          <div key={group.title}>
            <div className="border-b border-hairline bg-canvas-cream px-5 py-2.5">
              <p className="text-[11px] font-medium uppercase tracking-[0.08em] text-graphite">
                {group.title}
              </p>
            </div>
            {group.rows.map((row) => (
              <div
                key={row.name}
                className="grid gap-2 border-b border-hairline px-5 py-4 last:border-0 md:grid-cols-[1.05fr_0.38fr_1fr] md:items-start md:gap-6"
              >
                <p className="text-body-sm font-medium leading-relaxed text-ink">
                  {row.name}
                </p>
                <div>
                  <LicenseBadge row={row} />
                </div>
                <div>
                  <p className="text-[12px] leading-relaxed text-graphite">
                    {row.note}
                  </p>
                  <a
                    href={row.href}
                    target="_blank"
                    rel="noreferrer"
                    className="mt-1.5 inline-flex items-center gap-1 text-[11px] font-medium text-ink underline decoration-silver underline-offset-4 hover:decoration-electric-violet"
                  >
                    {row.source}
                    <ArrowUpRight className="size-3" aria-hidden="true" />
                  </a>
                </div>
              </div>
            ))}
          </div>
        ))}
      </div>

      <div className="mt-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-[11px] text-graphite">
          <span className="inline-flex items-center gap-1.5">
            <span className="size-1.5 bg-ink" aria-hidden="true" />
            Permissive license
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="size-1.5 bg-warning" aria-hidden="true" />
            Review required
          </span>
        </div>
        <p className="text-[12px] text-graphite">
          Aligned with the scope of record, 2026-12-01.
        </p>
      </div>
    </section>
  );
}
