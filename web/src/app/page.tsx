import type { Metadata } from "next";

import { Evidence } from "@/components/overview/evidence";
import { Hero } from "@/components/overview/hero";
import { OverviewCta } from "@/components/overview/overview-cta";
import { Pipeline } from "@/components/overview/pipeline";
import { Premise } from "@/components/overview/premise";
import { Safeguards } from "@/components/overview/safeguards";

export const metadata: Metadata = {
  title: "Face-conditioned voice research",
  description:
    "VOIX maps a face image to a distribution of synthetic voice candidates. A research demo — not an identity match, not impersonation, and not production.",
};

export default function OverviewPage() {
  return (
    <main>
      <Hero />
      <Premise />
      <Pipeline />
      <Evidence />
      <Safeguards />
      <OverviewCta />
    </main>
  );
}
