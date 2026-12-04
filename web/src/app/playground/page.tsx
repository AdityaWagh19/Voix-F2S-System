import type { Metadata } from "next";

import { ComingNext } from "@/components/coming-next";
import { PageIntro } from "@/components/page-intro";

export const metadata: Metadata = {
  title: "Playground",
  description:
    "Run the live VOIX face-to-voice path through the same-origin BFF. Upload a face, set the candidate count, and listen to synthetic results.",
};

export default function PlaygroundPage() {
  return (
    <main>
      <PageIntro
        label="Playground / live canonical path"
        title="Face in. Distribution out."
        description="The workbench will run the real asynchronous job API: face upload, consent, candidate settings, live progress, and waveform playback. Audio is available only after synthesis completes."
        aside={
          <div className="w-full max-w-[320px] border border-hairline bg-white p-5">
            <p className="label-mono">Planned surface</p>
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
                  <dt className="font-mono text-[10px] uppercase tracking-[1.1px] text-graphite">
                    {label}
                  </dt>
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
