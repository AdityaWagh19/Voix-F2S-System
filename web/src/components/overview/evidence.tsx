import { ArrowUpRight } from "lucide-react";

import { CountUp } from "@/components/motion/count-up";
import { GrowBar } from "@/components/motion/grow-bar";
import { Reveal, Stagger, StaggerItem } from "@/components/motion/reveal";
import {
  Accordion,
  AccordionContent,
  AccordionItem,
  AccordionTrigger,
} from "@/components/ui/accordion";
import { SectionIntro } from "@/components/editorial";

const retrieval = [
  {
    label: "Top-1",
    value: "9.3%",
    note: "The right voice was ranked first.",
    width: 18.6,
    highlight: "≈ 11× chance",
  },
  {
    label: "Top-5",
    value: "26.3%",
    note: "The right voice was in the top five.",
    width: 52.5,
    highlight: "",
  },
  {
    label: "Top-10",
    value: "40.7%",
    note: "The right voice was in the top ten.",
    width: 81.4,
    highlight: "",
  },
];

const chanceWidth = 1.7;

const notShown = [
  "Human listening quality, with no formal listening test",
  "Perceptual identity or impersonation",
  "Production readiness",
];

const metrics = [
  ["R@1", "0.0932"],
  ["R@5", "0.2627"],
  ["R@10", "0.4068"],
  ["Chance R@1", "0.0085"],
  ["Within-face cosine", "0.2678"],
  ["Across-face cosine", "0.0449"],
  ["Face margin", "0.2229"],
  ["Adapter output / target", "0.8736"],
  ["Target-mean baseline", "0.8980"],
];

export function Evidence() {
  return (
    <section className="container-page py-14 lg:py-20">
      <SectionIntro
        index="02"
        label="What we found"
        title="The signal is real. It is also modest."
        description={
          <p className="lead text-slate">
            On speakers the model had never heard, VOIX ranked the right voice
            far above chance, and still missed it most of the time.
          </p>
        }
      />

      <Stagger className="mt-10 grid gap-px border border-mist bg-mist sm:grid-cols-3">
        {retrieval.map((item) => (
          <StaggerItem key={item.label} className="bg-white p-6 sm:p-7">
            <article>
              <p className="text-[11px] font-medium uppercase tracking-[0.08em] text-slate">
                {item.label}
              </p>
              <p
                className="mt-4 text-[44px] font-light leading-none tracking-[-0.04em] tabular text-carbon"
                aria-label={item.value}
              >
                <CountUp
                  value={Number.parseFloat(item.value)}
                  suffix="%"
                  decimals={1}
                />
              </p>
              <p className="mt-3 text-body-sm leading-relaxed text-slate">
                {item.note}
              </p>

              <div className="relative mt-6 h-1 bg-ash">
                <GrowBar width={item.width} />
                <span
                  className="absolute -top-1 h-3 w-px bg-electric-blue"
                  style={{ left: `${chanceWidth}%` }}
                  aria-hidden="true"
                />
              </div>

              {item.highlight ? (
                <p className="mt-3 text-[11px] font-medium text-carbon">
                  {item.highlight}
                </p>
              ) : null}
            </article>
          </StaggerItem>
        ))}
      </Stagger>

      <Reveal
        className="mt-4 grid gap-8 border border-electric-blue bg-electric-blue p-6 text-white sm:p-8 lg:grid-cols-[1.15fr_0.85fr]"
        delay={0.08}
      >
        <div>
          <p className="eyebrow text-white/70">How to read this</p>
          <h3 className="mt-4 text-heading-sm font-medium tracking-[-0.02em] text-white">
            A retrieval test, not an identity test.
          </h3>
          <p className="mt-3 max-w-[560px] text-body-sm leading-relaxed text-white/80">
            The model sees a face and ranks voices from a held-out set. A top-1
            result means the right voice came first. That is evidence of a
            statistical link, not an identity match.
          </p>
          <p className="mt-4 text-[12px] leading-relaxed text-white/60">
            Chance top-1 is 0.85%, about 1 in 118. The blue marker shows
            chance.
          </p>
        </div>

        <div className="border-t border-white/25 pt-5 lg:border-l lg:border-t-0 lg:pl-8 lg:pt-0">
          <p className="eyebrow text-white/70">What this does not show</p>
          <ul className="mt-3">
            {notShown.map((item) => (
              <li
                key={item}
                className="flex gap-3 border-b border-white/20 py-2.5 first:pt-0 last:border-0 last:pb-0"
              >
                <span
                  className="mt-2 size-1 shrink-0 bg-white"
                  aria-hidden="true"
                />
                <span className="text-body-sm leading-relaxed text-white/80">
                  {item}
                </span>
              </li>
            ))}
          </ul>
        </div>
      </Reveal>

      <div className="mt-4 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <Accordion
          type="single"
          collapsible
          className="w-full border-t border-mist sm:max-w-[560px]"
        >
          <AccordionItem value="metrics">
            <AccordionTrigger className="text-body-sm font-medium">
              Full metrics and definitions
            </AccordionTrigger>
            <AccordionContent>
              <dl className="grid gap-x-8 gap-y-2 sm:grid-cols-2">
                {metrics.map(([label, value]) => (
                  <div
                    key={label}
                    className="flex items-baseline justify-between gap-4 border-b border-mist py-1.5"
                  >
                    <dt className="text-[12px] text-slate">{label}</dt>
                    <dd className="text-[13px] font-medium tabular text-carbon">
                      {value}
                    </dd>
                  </div>
                ))}
              </dl>
              <p className="mt-4">
                Retrieval@K is measured on the speaker-disjoint CFVN test split.
                Cosine values describe embedding geometry, not perceptual
                similarity. The adapter output is slightly below the target-mean
                baseline.
              </p>
            </AccordionContent>
          </AccordionItem>
        </Accordion>

        <a
          href="https://github.com/AdityaWagh19/Voix-F2S-System/blob/main/results/RESEARCH_STATUS.md"
          target="_blank"
          rel="noreferrer"
          className="inline-flex shrink-0 items-center gap-1.5 text-body-sm text-carbon underline decoration-mist underline-offset-4 hover:decoration-electric-blue"
        >
          Read the full research status
          <ArrowUpRight className="size-3.5" aria-hidden="true" />
        </a>
      </div>
    </section>
  );
}
