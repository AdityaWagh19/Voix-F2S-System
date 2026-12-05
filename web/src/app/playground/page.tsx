import type { Metadata } from "next";

import { ComingNext } from "@/components/coming-next";
import { PageIntro } from "@/components/page-intro";

export const metadata: Metadata = {
  title: "Playground",
  description:
    "The VOIX Playground workbench will run the real face-to-voice job API through the same-origin BFF, with consent, progress, metadata, and audio playback.",
};

export default function PlaygroundPage() {
  return (
    <main>
      <PageIntro
        label="Playground / live demo"
        title="Hear what a face suggests."
        description="Upload a face image, add a short line of text, and the workbench will generate a small set of synthetic voice candidates. It is being wired to the real model pipeline through a secure server proxy."
        aside={
          <div className="w-full max-w-[320px] border border-hairline bg-white p-5">
            <p className="eyebrow">Planned surface</p>
            <dl className="mt-5 space-y-3">
              {[
                ["Input", "1 face image"],
                ["Candidates", "1–10"],
                ["Audio", "24 kHz WAV"],
                ["Progress", "500 ms polling"],
              ].map(([label, value]) => (
                <div
                  key={label}
                  className="flex items-baseline justify-between gap-4 border-b border-hairline pb-3 last:border-0 last:pb-0"
                >
                  <dt className="text-[12px] text-graphite">{label}</dt>
                  <dd className="text-body-sm text-ink">{value}</dd>
                </div>
              ))}
            </dl>
          </div>
        }
      />
      <ComingNext
        title="The live workbench is the next build step."
        body="The API and the same-origin BFF are already in place. This page will be wired to the real job queue, not a mocked demo: upload validation, consent, progress, candidate metadata, and waveform playback."
        note="Until this page is wired, the Overview is the only finished surface. The Playground will not present static or simulated output."
      />
    </main>
  );
}
