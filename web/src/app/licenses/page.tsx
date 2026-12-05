import type { Metadata } from "next";

import { Consent } from "@/components/licenses/consent";
import { LicenseMatrix } from "@/components/licenses/license-matrix";
import { LicenseSummary } from "@/components/licenses/license-summary";
import { Permissions } from "@/components/licenses/permissions";
import { PublicUse } from "@/components/licenses/public-use";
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
        description="The code is MIT-licensed. The model weights and face-derived data are research-only. Public or commercial use is not permitted without license review and consent for every face used."
        aside={
          <div className="w-full max-w-[320px] border border-warning/25 bg-warning/5 p-5">
            <p className="text-[11px] font-medium uppercase tracking-[0.08em] text-warning">
              Current status
            </p>
            <p className="mt-4 text-subheading font-medium tracking-[-0.02em] text-ink">
              Research / demo only.
            </p>
            <p className="mt-2 text-body-sm leading-relaxed text-iron">
              No commercial deployment, no public face uploads, and no
              impersonation claims.
            </p>
            <dl className="mt-5 space-y-2 border-t border-warning/20 pt-4">
              {[
                ["Code", "MIT"],
                ["Weights", "Research-only"],
                ["Public use", "Blocked"],
              ].map(([label, value]) => (
                <div
                  key={label}
                  className="flex items-baseline justify-between gap-3"
                >
                  <dt className="text-[12px] text-graphite">{label}</dt>
                  <dd className="text-[12px] font-medium text-ink">{value}</dd>
                </div>
              ))}
            </dl>
          </div>
        }
      />

      <LicenseSummary />
      <LicenseMatrix />
      <Permissions />
      <Consent />
      <PublicUse />
    </main>
  );
}
