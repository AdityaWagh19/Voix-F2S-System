import { Check, Info, X } from "lucide-react";

import { SectionIntro } from "@/components/editorial";

const can = [
  "Read, fork, and modify the MIT-licensed code with attribution.",
  "Run the full stack locally for research, using faces you have permission to use.",
  "Inspect checkpoints, metrics, and evaluation code behind the reported numbers.",
  "Publish criticism, benchmarks, and reproductions that cite the project.",
];

const cannot = [
  "Deploy publicly or commercially while the weights remain research-only.",
  "Redistribute VoxCeleb2- or InsightFace-derived weights or features.",
  "Process a face without explicit, documented consent from that person.",
  "Present synthetic audio as a real person's voice or an identity match.",
  "Use VOIX for identity verification, impersonation, or surveillance.",
];

export function Permissions() {
  return (
    <section className="container-page py-16 lg:py-24">
      <SectionIntro
        index="03"
        label="Permissions"
        title="What the license allows — and what the project still forbids."
        description={
          <p className="lead text-iron">
            MIT removes most restrictions on the code. It does not override
            upstream model terms, dataset rights, or the consent rule for a
            person&apos;s face.
          </p>
        }
      />

      <div className="mt-12 grid gap-px border border-hairline bg-hairline md:grid-cols-2">
        <div className="bg-white p-6 sm:p-8">
          <div className="flex items-center gap-2.5">
            <span className="flex size-8 items-center justify-center border border-success/25 bg-success/5 text-success">
              <Check className="size-4" aria-hidden="true" />
            </span>
            <h3 className="text-subheading font-medium tracking-[-0.02em]">
              You can
            </h3>
          </div>
          <ul className="mt-6">
            {can.map((item) => (
              <li
                key={item}
                className="flex gap-3 border-b border-hairline py-3 first:pt-0 last:border-0 last:pb-0"
              >
                <Check
                  className="mt-0.5 size-3.5 shrink-0 text-success"
                  aria-hidden="true"
                />
                <span className="text-body-sm leading-relaxed text-iron">
                  {item}
                </span>
              </li>
            ))}
          </ul>
        </div>

        <div className="bg-white p-6 sm:p-8">
          <div className="flex items-center gap-2.5">
            <span className="flex size-8 items-center justify-center border border-error/20 bg-error/5 text-error">
              <X className="size-4" aria-hidden="true" />
            </span>
            <h3 className="text-subheading font-medium tracking-[-0.02em]">
              You cannot
            </h3>
          </div>
          <ul className="mt-6">
            {cannot.map((item) => (
              <li
                key={item}
                className="flex gap-3 border-b border-hairline py-3 first:pt-0 last:border-0 last:pb-0"
              >
                <X
                  className="mt-0.5 size-3.5 shrink-0 text-error"
                  aria-hidden="true"
                />
                <span className="text-body-sm leading-relaxed text-iron">
                  {item}
                </span>
              </li>
            ))}
          </ul>
        </div>
      </div>

      <div className="mt-4 flex gap-3 border border-hairline bg-linen p-4 sm:items-center">
        <Info
          className="mt-0.5 size-4 shrink-0 text-graphite sm:mt-0"
          aria-hidden="true"
        />
        <p className="text-[12px] leading-relaxed text-graphite">
          Some limits come from upstream licenses. Others are project scope and
          consent rules. Both apply. The scope of record is the final word when
          documents disagree.
        </p>
      </div>
    </section>
  );
}
