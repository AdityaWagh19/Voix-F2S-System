import Link from "next/link";
import { ArrowRight, ArrowUpRight } from "lucide-react";

import { Button } from "@/components/ui/button";
import { CandidateFan } from "./candidate-fan";

export function Hero() {
  return (
    <section className="container-page pb-12 pt-16 lg:pb-16 lg:pt-24">
      <div className="grid gap-10 lg:grid-cols-[1.2fr_0.8fr] lg:items-end">
        <div>
          <p
            className="eyebrow reveal-up flex items-center gap-2.5"
            style={{ animationDelay: "60ms" }}
          >
            <span
              className="size-1.5 shrink-0 bg-electric-violet"
              aria-hidden="true"
            />
            Face → voice / research demo
          </p>
          <h1
            className="display-xl reveal-up mt-8 max-w-[720px]"
            style={{ animationDelay: "120ms" }}
          >
            A face is a hint.
            <br />
            The voice is
            <br />
            <span className="text-electric-violet">generated</span>.
          </h1>
        </div>

        <div
          className="reveal-up max-w-[400px] lg:justify-self-end"
          style={{ animationDelay: "200ms" }}
        >
          <p className="lead text-iron">
            A face holds a faint hint of how someone might sound. VOIX reads
            that hint and creates a small set of new voices from it.
          </p>
          <p className="mt-5 border-t border-hairline pt-4 text-[13px] leading-relaxed text-graphite">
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
              className="inline-flex items-center gap-1.5 text-body-sm font-medium text-ink underline decoration-silver underline-offset-4 hover:decoration-electric-violet"
            >
              Read the limits
              <ArrowUpRight className="size-3.5" aria-hidden="true" />
            </Link>
          </div>
          <p className="mt-6 text-[12px] leading-relaxed text-graphite">
            One photo. Up to ten synthetic voices.
          </p>
        </div>
      </div>

      <CandidateFan />
    </section>
  );
}
