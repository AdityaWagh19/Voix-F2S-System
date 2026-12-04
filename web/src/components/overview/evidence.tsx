import { ArrowUpRight } from "lucide-react";

import { SectionIntro } from "@/components/editorial";

const retrieval = [
  { label: "R@1", value: 0.0932, note: "≈ 11× chance" },
  { label: "R@5", value: 0.2627, note: "" },
  { label: "R@10", value: 0.4068, note: "" },
];

const chance = 0.0085;
const scaleMax = 0.5;
const chancePct = (chance / scaleMax) * 100;

function RetrievalBar({
  label,
  value,
  note,
  delay,
}: {
  label: string;
  value: number;
  note: string;
  delay: number;
}) {
  const width = `${(value / scaleMax) * 100}%`;

  return (
    <div>
      <div className="flex items-baseline justify-between gap-4">
        <span className="font-mono text-[11px] uppercase tracking-[1.1px] text-graphite">
          {label}
        </span>
        <span className="flex items-baseline gap-2">
          {note ? (
            <span className="font-mono text-[10px] uppercase tracking-[0.8px] text-graphite">
              {note}
            </span>
          ) : null}
          <span className="font-mono text-[12px] tabular text-ink">
            {value.toFixed(4)}
          </span>
        </span>
      </div>
      <div className="relative mt-2 h-[6px] bg-white/80">
        <div
          className="bar-grow h-full bg-ink"
          style={{ width, animationDelay: `${delay}ms` }}
        />
        <span
          className="absolute -top-1 h-[14px] w-px bg-electric-violet"
          style={{ left: `${chancePct}%` }}
          aria-hidden="true"
        />
      </div>
    </div>
  );
}

export function Evidence() {
  return (
    <section className="container-page py-16 lg:py-24">
      <SectionIntro
        index="03"
        label="Evidence"
        title="Real metrics. Narrow claims."
        description={
          <p className="serif-note text-iron">
            The structural gate establishes non-collapse. It does not establish
            identification accuracy, perceptual quality, or a production-ready
            voice.
          </p>
        }
      />

      <div className="mt-12 border border-hairline bg-linen p-6 sm:p-8 lg:p-10">
        <div className="grid gap-10 lg:grid-cols-[1.05fr_0.95fr] lg:gap-16">
          <div>
            <div className="flex items-baseline justify-between gap-4">
              <p className="label-mono">Retrieval@K · CFVN test</p>
              <span className="font-mono text-[10px] uppercase tracking-[1.1px] text-graphite">
                Speaker-disjoint
              </span>
            </div>

            <h3 className="mt-5 text-heading-lg font-light tracking-[-0.03em]">
              R@1 is 11× chance.
            </h3>
            <p className="mt-3 max-w-[440px] text-body-sm leading-relaxed text-iron">
              The face→voice link is measurable but weak. Retrieval is a
              representation test, not a claim that a generated voice belongs to
              the person in the image.
            </p>

            <div className="mt-8 space-y-6">
              {retrieval.map((item, index) => (
                <RetrievalBar
                  key={item.label}
                  label={item.label}
                  value={item.value}
                  note={item.note}
                  delay={80 * index}
                />
              ))}
            </div>

            <div className="mt-6 flex items-center gap-3">
              <span className="h-3 w-px bg-electric-violet" aria-hidden="true" />
              <span className="font-mono text-[10px] uppercase tracking-[1.1px] text-graphite">
                Chance R@1 0.0085
              </span>
            </div>
          </div>

          <div className="border-t border-hairline pt-8 lg:border-l lg:border-t-0 lg:pl-10 lg:pt-0">
            <p className="label-mono">Embedding geometry</p>

            <dl className="mt-5 divide-y divide-hairline border-y border-hairline">
              {[
                ["Within-face cosine", "0.2678"],
                ["Across-face cosine", "0.0449"],
                ["Face margin", "0.2229"],
                ["Adapter output / target", "0.8736"],
                ["Target-mean baseline", "0.8980"],
              ].map(([label, value]) => (
                <div
                  key={label}
                  className="flex items-baseline justify-between gap-4 py-3"
                >
                  <dt className="text-body-sm text-iron">{label}</dt>
                  <dd className="font-mono text-[15px] tabular text-ink">
                    {value}
                  </dd>
                </div>
              ))}
            </dl>

            <div className="mt-8 border-l-2 border-warning/60 pl-4">
              <p className="text-body-sm leading-relaxed text-iron">
                The adapter output is slightly below the target-mean baseline.
                That is not an identity-accuracy result, and it is not evidence
                that the voice belongs to the face.
              </p>
            </div>

            <a
              href="https://github.com/AdityaWagh19/Voix-F2S-System/blob/main/results/RESEARCH_STATUS.md"
              target="_blank"
              rel="noreferrer"
              className="mt-6 inline-flex items-center gap-1.5 text-body-sm text-ink underline decoration-silver underline-offset-4 hover:decoration-electric-violet"
            >
              Read the full research status
              <ArrowUpRight className="size-3.5" aria-hidden="true" />
            </a>
          </div>
        </div>
      </div>

      <div className="mt-6 grid gap-4 sm:grid-cols-3">
        {[
          "No human MOS or CMOS",
          "No perceptual identity study",
          "Diversity is measured in embedding space",
        ].map((item) => (
          <div key={item} className="border-t border-hairline pt-3">
            <p className="font-mono text-[10px] uppercase leading-relaxed tracking-[1.1px] text-graphite">
              {item}
            </p>
          </div>
        ))}
      </div>
    </section>
  );
}
