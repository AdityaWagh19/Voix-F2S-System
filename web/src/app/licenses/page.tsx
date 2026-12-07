import type { Metadata } from "next";

import { LicenseMatrix } from "@/components/licenses/license-matrix";
import { LicenseSummary } from "@/components/licenses/license-summary";
import { Permissions } from "@/components/licenses/permissions";
import { PageIntro } from "@/components/page-intro";

export const metadata: Metadata = {
  title: "Licenses and scope",
  description:
    "VOIX application code is MIT-licensed. Trained weights and face-derived features remain research-only and VoxCeleb2/InsightFace-derived. Public and commercial use stays blocked until every layer is cleared.",
};

export default function LicensesPage() {
  return (
    <main>
      <PageIntro
        label="Licenses and scope"
        title="Open code. Restricted weights."
        description="The application code is open under MIT. The trained checkpoints, face data, and upstream models come with separate conditions, so public and commercial use stays blocked until all of them are cleared."
      />

      <LicenseSummary />
      <LicenseMatrix />
      <Permissions />
    </main>
  );
}
