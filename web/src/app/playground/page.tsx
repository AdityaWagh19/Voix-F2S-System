import type { Metadata } from "next";

import { PageIntro } from "@/components/page-intro";
import { FieldBackdrop } from "@/components/playground/field-backdrop";
import { SystemStatus } from "@/components/playground/system-status";
import { Workbench } from "@/components/playground/workbench";

export const metadata: Metadata = {
  title: "Playground",
  description:
    "Run the real VOIX face-to-voice job API as a live session: source, line, candidate takes, consent, real waveforms, and honest rate-limit states.",
};

export default function PlaygroundPage() {
  return (
    <main className="relative isolate">
      <FieldBackdrop />

      <PageIntro
        label="Playground / live session"
        title="Hear what a face suggests."
        description="Upload a face you have permission to use, keep the validated line or write your own, and send one real job to the local VOIX stack. The session returns synthetic voice takes — not a recording, not an identity match, and not an impersonation."
        aside={<SystemStatus />}
      />

      <section className="container-page pb-24">
        <Workbench />
      </section>
    </main>
  );
}
