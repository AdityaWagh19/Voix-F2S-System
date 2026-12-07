import { AudioLines, Code2, Database } from "lucide-react";

import { Stagger, StaggerItem } from "@/components/motion/reveal";

const layers = [
  {
    icon: Code2,
    index: "01",
    label: "Code",
    title: "MIT.",
    body: "Read, fork, and modify the application, API, web interface, and tests with attribution.",
  },
  {
    icon: Database,
    index: "02",
    label: "Weights & data",
    title: "Research-only.",
    body: "Checkpoints and face-derived features carry VoxCeleb2 and InsightFace terms. MIT does not relicense them.",
  },
  {
    icon: AudioLines,
    index: "03",
    label: "Output",
    title: "Synthetic.",
    body: "Generated audio is a new voice, not the person in the image. Public use requires disclosure and consent from the person shown.",
  },
];

export function LicenseSummary() {
  return (
    <section className="container-page pb-4">
      <Stagger className="grid gap-px border border-mist bg-mist md:grid-cols-3">
        {layers.map((layer) => {
          const Icon = layer.icon;
          return (
            <StaggerItem
              key={layer.label}
              className="group bg-white p-6 transition-colors duration-200 ease-editorial hover:bg-white"
            >
              <article>
                <div className="flex items-center justify-between">
                  <span className="text-[11px] font-medium tabular text-slate">
                    {layer.index}
                  </span>
                  <Icon
                    className="size-4 text-slate transition-[color,transform] duration-300 ease-editorial group-hover:scale-110 group-hover:text-carbon"
                    aria-hidden="true"
                  />
                </div>
                <p className="eyebrow mt-6">{layer.label}</p>
                <h2 className="mt-2 text-heading-sm font-medium tracking-[-0.02em]">
                  {layer.title}
                </h2>
                <p className="mt-3 text-body-sm leading-relaxed text-slate">
                  {layer.body}
                </p>
              </article>
            </StaggerItem>
          );
        })}
      </Stagger>
      <p className="mt-3 text-[12px] leading-relaxed text-slate">
        A plain-language summary, not legal advice. The upstream license text
        controls.
      </p>
    </section>
  );
}
