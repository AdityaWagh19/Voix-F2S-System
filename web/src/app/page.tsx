import type { Metadata } from "next";

import { Evidence } from "@/components/overview/evidence";
import { Hero } from "@/components/overview/hero";
import { OverviewCta } from "@/components/overview/overview-cta";
import { Pipeline } from "@/components/overview/pipeline";

export const metadata: Metadata = {
  title: "A face is a hint",
  description:
    "VOIX studies the faint statistical link between faces and voices, then samples a small range of synthetic voices. A research demo — not an identity match, not impersonation, and not production.",
};

export default function OverviewPage() {
  return (
    <main>
      <Hero />
      <Pipeline />
      <Evidence />
      <OverviewCta />
    </main>
  );
}
