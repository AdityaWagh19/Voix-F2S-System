import { ArrowUpRight, ShieldAlert } from "lucide-react";

import { SectionLabel } from "@/components/editorial";
import { Button } from "@/components/ui/button";

const gates = [
  {
    title: "License review",
    body: "Confirm that every model, dataset, and dependency permits the intended public or commercial use.",
  },
  {
    title: "Face and voice consent",
    body: "Document permission for every face and voice, including any reference audio used to build a voice.",
  },
  {
    title: "Weight rights",
    body: "Replace or license the research-only checkpoints. MIT on the code does not grant rights to the weights.",
  },
  {
    title: "Disclosure and watermarking",
    body: "Label every output as synthetic and enable provenance watermarking by default, not as an optional extra.",
  },
  {
    title: "Privacy and biometric review",
    body: "Assess data-protection, biometric, and jurisdiction-specific obligations before accepting any face.",
  },
  {
    title: "Pre-registered evaluation",
    body: "Define quality and safety thresholds, a listener study, and incident handling before launch.",
  },
];

export function PublicUse() {
  return (
    <section className="container-page py-16 lg:py-24">
      <div className="grid gap-10 lg:grid-cols-[1.08fr_0.92fr] lg:gap-16">
        <div>
          <SectionLabel index="05">Before launch</SectionLabel>
          <h2 className="display-md mt-5 max-w-[580px]">
            Six gates before any public use.
          </h2>
          <p className="lead mt-6 max-w-[520px] text-iron">
            None of these gates is cleared today. Passing them is a prerequisite
            for a public demo, not a checklist for a marketing page.
          </p>

          <ol className="mt-8 border-t border-hairline">
            {gates.map((gate, index) => (
              <li
                key={gate.title}
                className="flex gap-4 border-b border-hairline py-4 first:pt-4"
              >
                <span className="mt-0.5 text-[11px] font-medium tabular text-graphite">
                  0{index + 1}
                </span>
                <div>
                  <p className="text-body-sm font-medium text-ink">
                    {gate.title}
                  </p>
                  <p className="mt-1 text-body-sm leading-relaxed text-graphite">
                    {gate.body}
                  </p>
                </div>
              </li>
            ))}
          </ol>
        </div>

        <aside className="h-fit border border-warning/25 bg-warning/5 p-6 lg:sticky lg:top-10">
          <div className="flex items-center gap-2 text-warning">
            <ShieldAlert className="size-4" aria-hidden="true" />
            <p className="text-[11px] font-semibold uppercase tracking-[0.08em]">
              Current status
            </p>
          </div>
          <p className="mt-5 text-heading-sm font-medium tracking-[-0.02em] text-ink">
            Public and commercial use is blocked.
          </p>
          <p className="mt-3 text-body-sm leading-relaxed text-iron">
            The code is public, but the weights and face-derived features are
            not cleared for deployment. No public face uploads are permitted.
          </p>

          <dl className="mt-6 space-y-3 border-t border-warning/20 pt-5">
            {[
              ["Code", "MIT"],
              ["Weights", "Research-only"],
              ["Commercial use", "Blocked"],
              ["Face consent", "Required"],
            ].map(([label, value]) => (
              <div key={label} className="flex items-baseline justify-between gap-4">
                <dt className="text-[12px] text-graphite">{label}</dt>
                <dd className="text-right text-[12px] font-medium text-ink">
                  {value}
                </dd>
              </div>
            ))}
          </dl>

          <div className="mt-6 border-t border-warning/20 pt-5">
            <p className="text-[11px] font-medium uppercase tracking-[0.08em] text-graphite">
              The record
            </p>
            <ul className="mt-3 space-y-2">
              {[
                {
                  label: "Scope of record",
                  href: "https://github.com/AdityaWagh19/Voix-F2S-System/blob/main/docs/SCOPE.md",
                },
                {
                  label: "Artifact manifest",
                  href: "https://github.com/AdityaWagh19/Voix-F2S-System/blob/main/configs/artifacts.yaml",
                },
                {
                  label: "Research status",
                  href: "https://github.com/AdityaWagh19/Voix-F2S-System/blob/main/results/RESEARCH_STATUS.md",
                },
              ].map((link) => (
                <li key={link.label}>
                  <a
                    href={link.href}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1.5 text-body-sm text-ink underline decoration-silver underline-offset-4 hover:decoration-electric-violet"
                  >
                    {link.label}
                    <ArrowUpRight className="size-3.5" aria-hidden="true" />
                  </a>
                </li>
              ))}
            </ul>
          </div>
        </aside>
      </div>

      <div className="mt-16 border border-hairline bg-linen p-6 sm:p-8 lg:mt-24 lg:p-12">
        <div className="grid gap-10 lg:grid-cols-[1.2fr_0.8fr] lg:items-end">
          <div>
            <p className="eyebrow">The short version</p>
            <h2 className="display-lg mt-5 max-w-[680px]">
              MIT covers the code.
              <br />
              Nothing else.
            </h2>
            <p className="mt-6 max-w-[560px] text-body leading-relaxed text-iron">
              The repository is open so the work can be inspected, reproduced,
              and criticized. The model weights and face-derived features keep
              their upstream restrictions.
            </p>
          </div>
          <div className="flex flex-wrap gap-2 lg:justify-self-end">
            <Button asChild size="lg">
              <a
                href="https://github.com/AdityaWagh19/Voix-F2S-System/blob/main/LICENSE"
                target="_blank"
                rel="noreferrer"
              >
                Read the MIT license
                <ArrowUpRight />
              </a>
            </Button>
            <Button asChild variant="outline" size="lg">
              <a
                href="https://github.com/AdityaWagh19/Voix-F2S-System/blob/main/docs/SCOPE.md"
                target="_blank"
                rel="noreferrer"
              >
                Scope of record
                <ArrowUpRight />
              </a>
            </Button>
          </div>
        </div>
      </div>

      <p className="mt-4 text-[12px] leading-relaxed text-graphite">
        License names are provided for orientation. Read the upstream license
        text before relying on any term. This page is not legal advice.
      </p>
    </section>
  );
}
