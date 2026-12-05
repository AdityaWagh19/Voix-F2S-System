import type { Metadata } from "next";

import { PageIntro } from "@/components/page-intro";
import { SystemStatus } from "@/components/playground/system-status";
import { Workbench } from "@/components/playground/workbench";

export const metadata: Metadata = {
  title: "Playground",
  description:
    "Run the real VOIX face-to-voice job API through the same-origin BFF: consent, progress, candidate metadata, and honest audio playback.",
};

export default function PlaygroundPage() {
  return (
    <main>
      <PageIntro
        label="Playground / live workbench"
        title="Hear what a face suggests."
        description="Upload a face you have permission to use, write one line, and run the real VOIX stack on a local GPU. The workbench returns synthetic voice candidates — not a recording, not an identity match, and not an impersonation."
        aside={<SystemStatus />}
      />

      <section className="container-page pb-24">
        <Workbench />
      </section>
    </main>
  );
}
