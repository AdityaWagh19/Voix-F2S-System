import Link from "next/link";
import {
  ArrowRight,
  ArrowUpRight,
  ShieldCheck,
  TimerReset,
  Trash2,
} from "lucide-react";

import { Button } from "@/components/ui/button";

const facts = [
  ["Input", "One face photo"],
  ["Output", "1 to 10 synthetic voices"],
  ["Audio", "WAV download"],
  ["Availability", "Live demo"],
  ["License", "Research-only"],
];

const guardrails = [
  {
    icon: ShieldCheck,
    label: "Consent",
    value: "Required for every face",
  },
  {
    icon: Trash2,
    label: "Privacy",
    value: "Photo deleted after each attempt",
  },
  {
    icon: TimerReset,
    label: "Storage",
    value: "Audio expires after one hour",
  },
];

export function OverviewCta() {
  return (
    <section className="container-page pb-24 pt-4 lg:pb-32">
      <div className="border border-hairline bg-linen p-6 sm:p-8 lg:p-12">
        <div className="grid gap-10 lg:grid-cols-[1.2fr_0.8fr] lg:items-end">
          <div>
            <p className="eyebrow">03 / Try it</p>
            <h2 className="display-lg mt-5 max-w-[680px]">
              Hear it for yourself.
              <br />
              Then read the limits.
            </h2>
            <p className="mt-6 max-w-[540px] text-body leading-relaxed text-iron">
              Start with a photo you have permission to use. Listen to the
              voices it suggests, then check what this demo can and cannot do.
            </p>
            <div className="mt-8 flex flex-wrap gap-2">
              <Button asChild size="lg">
                <Link href="/playground">
                  Open the Playground
                  <ArrowRight />
                </Link>
              </Button>
              <Button asChild variant="outline" size="lg">
                <Link href="/licenses">
                  Read the licenses
                  <ArrowUpRight />
                </Link>
              </Button>
            </div>
          </div>

          <div className="border border-hairline bg-white p-5">
            <div className="flex items-center justify-between gap-4">
              <span className="eyebrow">At a glance</span>
              <span className="flex items-center gap-2 text-[11px] font-medium uppercase tracking-[0.06em] text-success">
                <span className="size-1.5 bg-success" aria-hidden="true" />
                Research demo
              </span>
            </div>

            <dl className="mt-6 space-y-3">
              {facts.map(([label, value]) => (
                <div
                  key={label}
                  className="flex items-baseline justify-between gap-4 border-b border-hairline pb-3 last:border-0 last:pb-0"
                >
                  <dt className="text-[12px] text-graphite">{label}</dt>
                  <dd className="text-right text-body-sm text-ink">{value}</dd>
                </div>
              ))}
            </dl>
          </div>
        </div>

        <div className="mt-10 grid gap-px border border-hairline bg-hairline sm:grid-cols-3">
          {guardrails.map((guardrail) => {
            const Icon = guardrail.icon;
            return (
              <div
                key={guardrail.label}
                className="flex items-center gap-3 bg-white p-4"
              >
                <span className="flex size-8 shrink-0 items-center justify-center border border-hairline text-ink">
                  <Icon className="size-4" aria-hidden="true" />
                </span>
                <div>
                  <p className="text-[11px] font-medium uppercase tracking-[0.06em] text-graphite">
                    {guardrail.label}
                  </p>
                  <p className="mt-1 text-body-sm text-ink">{guardrail.value}</p>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
