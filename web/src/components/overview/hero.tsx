import Link from "next/link";
import { ArrowRight, ArrowUpRight } from "lucide-react";

import { Button } from "@/components/ui/button";
import { CandidateFan } from "./candidate-fan";

export function Hero() {
  return (
    <section className="container-page pb-12 pt-16 lg:pb-16 lg:pt-24">
      <div className="grid gap-10 lg:grid-cols-[1.4fr_0.6fr] lg:items-end">
        <div>
          <p
            className="eyebrow reveal-up"
            style={{ animationDelay: "60ms" }}
          >
            Face → voice / research demo
          </p>
          <h1
            className="display-xl reveal-up mt-6 max-w-[840px]"
            style={{ animationDelay: "120ms" }}
          >
            A face suggests a voice.
            <br />
            Not <span className="text-electric-violet">the person&apos;s</span>{" "}
            voice.
          </h1>
        </div>

        <div
          className="reveal-up max-w-[400px] lg:justify-self-end"
          style={{ animationDelay: "200ms" }}
        >
          <p className="lead text-iron">
            VOIX turns one face image into a small range of synthetic voices.
            It is a research demo, not an identity match or an impersonation
            tool.
          </p>
          <div className="mt-6 flex flex-wrap items-center gap-x-5 gap-y-3">
            <Button asChild>
              <Link href="/playground">
                Open the Playground
                <ArrowRight />
              </Link>
            </Button>
            <Link
              href="/licenses"
              className="inline-flex items-center gap-1.5 text-body-sm font-medium text-ink underline decoration-silver underline-offset-4 hover:decoration-electric-violet"
            >
              Read the limits
              <ArrowUpRight className="size-3.5" aria-hidden="true" />
            </Link>
          </div>
          <p className="mt-6 text-[12px] leading-relaxed text-graphite">
            1 face · up to 10 synthetic voices · 24 kHz audio
          </p>
          <a
            href="#how-it-works"
            className="mt-2 inline-flex text-[12px] font-medium text-ink underline decoration-silver underline-offset-4 hover:decoration-electric-violet"
          >
            See how it works
          </a>
        </div>
      </div>

      <CandidateFan />
    </section>
  );
}
