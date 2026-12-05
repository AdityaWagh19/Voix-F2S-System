import type { Metadata } from "next";

import { LicenseMatrix } from "@/components/licenses/license-matrix";
import { LicenseSummary } from "@/components/licenses/license-summary";
import { Permissions } from "@/components/licenses/permissions";
import { PageIntro } from "@/components/page-intro";

export const metadata: Metadata = {
  title: "Licenses and scope",
  description:
    "VOIX code is MIT-licensed. Trained weights and face-derived features remain research-only and VoxCeleb2/InsightFace-derived. Public or commercial use is blocked pending review and consent.",
};

export default function LicensesPage() {
  return (
    <main>
      <PageIntro
        label="Licenses / scope"
        title="Open code. Restricted weights."
        description="The code is MIT-licensed. The trained checkpoints and face-derived features keep their upstream restrictions, so public or commercial use is blocked."
      />

      <LicenseSummary />
      <LicenseMatrix />
      <Permissions />
    </main>
  );
}
