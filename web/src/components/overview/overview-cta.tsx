import Link from "next/link";
import { ArrowRight, ArrowUpRight } from "lucide-react";

import { Button } from "@/components/ui/button";

const facts = [
  ["Input", "1 face image"],
  ["Output", "1–10 candidates"],
  ["Audio", "24 kHz mono WAV"],
  ["Compute", "CUDA, with CPU fallback"],
  ["Weights", "Research-only"],
];

export function OverviewCta() {
  return (
    <section className="container-page pb-24 pt-8 lg:pb-32">
      <div className="border border-hairline bg-linen p-6 sm:p-8 lg:p-12">
        <div className="grid gap-10 lg:grid-cols-[1.2fr_0.8fr] lg:items-end">
          <div>
            <p className="label-mono">05 / Try it</p>
            <h2 className="display-lg mt-5 max-w-[680px]">
              The demo is live.
              <br />
              The claim is not.
            </h2>
            <p className="mt-6 max-w-[540px] text-body leading-relaxed text-iron">
              Run the canonical path on an image you have permission to use.
              Listen to the candidates, inspect the metadata, and read the
              limits before you share anything.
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
              <span className="label-mono">Canonical path</span>
              <span className="flex items-center gap-2 font-mono text-[10px] uppercase tracking-[1.1px] text-success">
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
                  <dt className="font-mono text-[10px] uppercase tracking-[1.1px] text-graphite">
                    {label}
                  </dt>
                  <dd className="text-body-sm text-ink">{value}</dd>
                </div>
              ))}
            </dl>
          </div>
        </div>
      </div>
    </section>
  );
}
