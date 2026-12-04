import type { Metadata } from "next";

import { ComingNext } from "@/components/coming-next";
import { PageIntro } from "@/components/page-intro";

export const metadata: Metadata = {
  title: "Licenses",
  description:
    "VOIX code is MIT-licensed. Model weights remain research-only and VoxCeleb2/InsightFace-derived. Public or commercial use is blocked pending review and consent.",
};

export default function LicensesPage() {
  return (
    <main>
      <PageIntro
        label="Licenses / scope"
        title="Open code. Restricted weights."
        description="The repository's MIT license covers code, not model weights, dataset-derived features, or third-party components. Public or commercial use remains blocked pending license review and consent for every face used."
        aside={
          <div className="w-full max-w-[320px] border border-warning/25 bg-warning/5 p-5">
            <p className="font-mono text-[10px] uppercase tracking-[1.1px] text-warning">
              Current status
            </p>
            <p className="mt-4 text-subheading font-light tracking-[-0.02em] text-ink">
              Research / demo only.
            </p>
            <p className="mt-2 text-body-sm leading-relaxed text-iron">
              No commercial deployment, no public face uploads, and no
              impersonation claims.
            </p>
          </div>
        }
      />
      <ComingNext
        title="The full license matrix is the next build step."
        body="This page will list the MIT code license, the research-only VoxCeleb2-derived weights, InsightFace's non-commercial terms, MediaPipe and SpeechBrain's Apache-2.0 components, and the upstream terms for StyleTTS2 and AudioSeal."
        note="The short version: MIT applies to code only. The weights and dataset-derived features do not inherit that permission."
      />
    </main>
  );
}
