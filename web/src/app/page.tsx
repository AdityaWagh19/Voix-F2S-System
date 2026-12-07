import type { Metadata } from "next";

import { Evidence } from "@/components/overview/evidence";
import { Hero } from "@/components/overview/hero";
import { OverviewCta } from "@/components/overview/overview-cta";
import { Pipeline } from "@/components/overview/pipeline";

export const metadata: Metadata = {
  title: "A face is a hint",
  description:
    "VOIX reads the faint link between a face and a voice, then creates a small set of new synthetic voices. A research demo, not an identity match and not an impersonation tool.",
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
