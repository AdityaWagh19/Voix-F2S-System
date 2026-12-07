import { ArrowUpRight, Check, ShieldAlert, X } from "lucide-react";

import { SectionIntro } from "@/components/editorial";
import { Reveal, Stagger, StaggerItem } from "@/components/motion/reveal";
import { Button } from "@/components/ui/button";

const can = [
  "Read, fork, and modify the MIT-licensed code with attribution.",
  "Run the full stack locally for research, using faces you have permission to use.",
  "Inspect checkpoints, metrics, and evaluation code behind the reported numbers.",
];

const cannot = [
  "Deploy publicly or commercially while the weights remain research-only.",
  "Redistribute VoxCeleb2- or InsightFace-derived weights or features.",
  "Process a face without explicit, documented consent from that person.",
  "Present synthetic audio as a real person's voice, or use it for identity verification, impersonation, or surveillance.",
];

const status = [
  ["Code", "MIT"],
  ["Weights", "Research-only"],
  ["Commercial use", "Blocked"],
  ["Face consent", "Required"],
];

export function Permissions() {
  return (
    <section className="container-page py-14 lg:py-20">
      <SectionIntro
        index="02"
        label="Permissions"
        title="Use the code. Don't deploy the model."
        description={
          <p className="lead text-slate">
            The MIT license covers the repository. It does not override upstream
            model terms, dataset rights, or the consent rule for a person&apos;s
            face.
          </p>
        }
      />

      <Stagger className="mt-10 grid gap-px border border-mist bg-mist md:grid-cols-2">
        <StaggerItem className="bg-white p-6 sm:p-8">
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
                className="flex gap-3 border-b border-mist py-3 first:pt-0 last:border-0 last:pb-0"
              >
                <Check
                  className="mt-0.5 size-3.5 shrink-0 text-success"
                  aria-hidden="true"
                />
                <span className="text-body-sm leading-relaxed text-slate">
                  {item}
                </span>
              </li>
            ))}
          </ul>
        </StaggerItem>

        <StaggerItem className="bg-white p-6 sm:p-8">
          <div className="flex items-center gap-2.5">
            <span className="flex size-8 items-center justify-center border border-error/20 bg-error/5 text-error">
              <X className="size-4" aria-hidden="true" />
            </span>
            <h3 className="text-subheading font-medium tracking-[-0.02em]">
              Still blocked
            </h3>
          </div>
          <ul className="mt-6">
            {cannot.map((item) => (
              <li
                key={item}
                className="flex gap-3 border-b border-mist py-3 first:pt-0 last:border-0 last:pb-0"
              >
                <X
                  className="mt-0.5 size-3.5 shrink-0 text-error"
                  aria-hidden="true"
                />
                <span className="text-body-sm leading-relaxed text-slate">
                  {item}
                </span>
              </li>
            ))}
          </ul>
        </StaggerItem>
      </Stagger>

      <Reveal className="mt-4 border border-warning/25 bg-warning/5 p-5 sm:p-6" delay={0.08}>
        <div className="flex gap-3">
          <ShieldAlert
            className="mt-0.5 size-4 shrink-0 text-warning"
            aria-hidden="true"
          />
          <div className="min-w-0">
            <p className="text-[11px] font-semibold uppercase tracking-[0.08em] text-warning">
              Current status
            </p>
            <h3 className="mt-2 text-subheading font-medium tracking-[-0.02em] text-carbon">
              Public and commercial use is blocked.
            </h3>
            <p className="mt-2 max-w-[680px] text-body-sm leading-relaxed text-slate">
              VoxCeleb2 data, InsightFace models, and StyleTTS2 weights keep
              VOIX research-only. Public use would need a license review, clear
              rights to the weights, documented consent, disclosure, and a
              privacy review.
            </p>

            <dl className="mt-4 flex flex-wrap gap-x-6 gap-y-2 border-t border-warning/20 pt-4">
              {status.map(([label, value]) => (
                <div key={label} className="flex items-baseline gap-2">
                  <dt className="text-[12px] text-slate">{label}</dt>
                  <dd className="text-[12px] font-medium text-carbon">{value}</dd>
                </div>
              ))}
            </dl>

            <div className="mt-5 flex flex-wrap gap-2">
              <Button asChild variant="outline" size="sm">
                <a
                  href="https://github.com/AdityaWagh19/Voix-F2S-System/blob/main/LICENSE"
                  target="_blank"
                  rel="noreferrer"
                >
                  Read the MIT license
                  <ArrowUpRight />
                </a>
              </Button>
              <Button asChild variant="ghost" size="sm">
                <a
                  href="https://github.com/AdityaWagh19/Voix-F2S-System/blob/main/docs/SCOPE.md"
                  target="_blank"
                  rel="noreferrer"
                >
                  Read the project scope
                  <ArrowUpRight />
                </a>
              </Button>
            </div>
          </div>
        </div>
      </Reveal>
    </section>
  );
}
