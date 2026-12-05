import { AudioLines, KeyRound, ShieldCheck, TimerReset } from "lucide-react";

import { SectionIntro } from "@/components/editorial";

const items = [
  {
    icon: KeyRound,
    title: "Your key stays server-side",
    body: "The browser talks to a same-origin proxy. The API key never reaches client JavaScript.",
    tag: "Server-side",
  },
  {
    icon: ShieldCheck,
    title: "Consent is required",
    body: "Every job needs an explicit consent confirmation. Only the consent version is stored, not the face image as history.",
    tag: "Required",
  },
  {
    icon: TimerReset,
    title: "Uploads are temporary",
    body: "Faces are re-encoded, stripped of metadata, and deleted after the synthesis attempt. Jobs expire after one hour by default.",
    tag: "1 hour",
  },
  {
    icon: AudioLines,
    title: "Fallbacks are labeled",
    body: "If the neural path falls back to a formant voice, the result says so. Watermarking is optional and reported per candidate.",
    tag: "Labeled",
  },
];

export function Safeguards() {
  return (
    <section className="container-page py-16 lg:py-24">
      <SectionIntro
        index="04"
        label="Safety"
        title="Designed to be hard to misuse."
        description={
          <p className="lead text-iron">
            The demo is deliberately narrow: one face, one text prompt, a small
            candidate set. The guardrails are part of the product, not an
            afterthought.
          </p>
        }
      />

      <div className="mt-12 grid gap-px border border-hairline bg-hairline sm:grid-cols-2 lg:grid-cols-4">
        {items.map((item) => {
          const Icon = item.icon;
          return (
            <article key={item.title} className="bg-white p-6">
              <span className="flex size-10 items-center justify-center border border-hairline text-ink">
                <Icon className="size-4" aria-hidden="true" />
              </span>
              <h3 className="mt-6 text-subheading font-medium tracking-[-0.02em]">
                {item.title}
              </h3>
              <p className="mt-3 text-body-sm leading-relaxed text-graphite">
                {item.body}
              </p>
              <p className="mt-6 text-[11px] font-medium uppercase tracking-[0.06em] text-graphite">
                {item.tag}
              </p>
            </article>
          );
        })}
      </div>
    </section>
  );
}
