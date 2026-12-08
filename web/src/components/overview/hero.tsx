import Link from "next/link";
import { ArrowRight, ArrowUpRight } from "lucide-react";

import { Parallax } from "@/components/motion/parallax";
import { LineReveal, Reveal } from "@/components/motion/reveal";
import { Button } from "@/components/ui/button";
import { CandidateFan } from "./candidate-fan";

export function Hero() {
  return (
    <section className="container-page pb-12 pt-16 lg:pb-16 lg:pt-24">
      <div className="grid gap-10 lg:grid-cols-[1.2fr_0.8fr] lg:items-end">
        <div>
          <Reveal y={10}>
            <p className="eyebrow flex items-center gap-2.5">
              <span
                className="size-1.5 shrink-0 bg-electric-blue"
                aria-hidden="true"
              />
              Face → voice / research demo
            </p>
          </Reveal>
          <h1 className="display-xl mt-8 max-w-[720px]">
            <LineReveal delay={0.08}>A face is a hint.</LineReveal>
            <LineReveal delay={0.16}>The voice is</LineReveal>
            <LineReveal delay={0.24}>
              <span className="text-electric-blue">generated</span>.
            </LineReveal>
          </h1>
        </div>

        <Reveal
          className="max-w-[400px] lg:justify-self-end"
          delay={0.18}
          y={20}
        >
          <p className="lead text-slate">
            A face holds a faint hint of how someone might sound. VOIX reads
            that hint and creates a small set of new voices from it.
          </p>
          <p className="mt-5 border-t border-mist pt-4 text-[13px] leading-relaxed text-slate">
            Every result is a new synthetic voice. It is not a recording of the
            person in the photo, and it is not an identity match.
          </p>
          <div className="mt-7 flex flex-wrap items-center gap-x-5 gap-y-3">
            <Button asChild>
              <Link href="/playground">
                Open the Playground
                <ArrowRight />
              </Link>
            </Button>
            <Link
              href="/licenses"
              className="inline-flex items-center gap-1.5 text-body-sm font-medium text-carbon underline decoration-mist underline-offset-4 hover:decoration-electric-blue"
            >
              Read the limits
              <ArrowUpRight className="size-3.5" aria-hidden="true" />
            </Link>
          </div>
          <p className="mt-6 text-[12px] leading-relaxed text-slate">
            One photo. Up to ten synthetic voices.
          </p>
        </Reveal>
      </div>

      <Parallax className="mt-12 lg:mt-16" distance={26}>
        <Reveal delay={0.28} y={24}>
          <CandidateFan />
        </Reveal>
      </Parallax>
    </section>
  );
}
