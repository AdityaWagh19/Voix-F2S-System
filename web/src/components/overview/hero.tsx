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
            className="label-mono reveal-up"
            style={{ animationDelay: "60ms" }}
          >
            Face → voice / research demo
          </p>
          <h1
            className="display-xl reveal-up mt-6 max-w-[840px]"
            style={{ animationDelay: "120ms" }}
          >
            A face is not a voice.
            <br />
            It is a{" "}
            <span className="text-electric-violet">distribution</span>.
          </h1>
        </div>

        <div
          className="reveal-up max-w-[400px] lg:justify-self-end"
          style={{ animationDelay: "200ms" }}
        >
          <p className="serif-note text-iron">
            VOIX maps a face image to a distribution of synthetic voice
            candidates. It is a research demo — not an identity match, not
            impersonation, and not a production system.
          </p>
          <div className="mt-6 flex flex-wrap gap-2">
            <Button asChild>
              <Link href="/playground">
                Open the Playground
                <ArrowRight />
              </Link>
            </Button>
            <Button asChild variant="ghost">
              <Link href="/licenses">
                Read the limits
                <ArrowUpRight />
              </Link>
            </Button>
          </div>
          <p className="mt-6 font-mono text-[10px] uppercase leading-relaxed tracking-[1.2px] text-graphite">
            1 face · 1–10 candidates · 24 kHz WAV
          </p>
        </div>
      </div>

      <CandidateFan />
    </section>
  );
}
