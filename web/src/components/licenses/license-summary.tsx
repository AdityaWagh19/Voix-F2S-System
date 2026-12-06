import { AudioLines, Code2, Database } from "lucide-react";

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
      <div className="grid gap-px border border-hairline bg-hairline md:grid-cols-3">
        {layers.map((layer) => {
          const Icon = layer.icon;
          return (
            <article key={layer.label} className="bg-white p-6">
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-medium tabular text-graphite">
                  {layer.index}
                </span>
                <Icon className="size-4 text-graphite" aria-hidden="true" />
              </div>
              <p className="eyebrow mt-6">{layer.label}</p>
              <h2 className="mt-2 text-heading-sm font-medium tracking-[-0.02em]">
                {layer.title}
              </h2>
              <p className="mt-3 text-body-sm leading-relaxed text-graphite">
                {layer.body}
              </p>
            </article>
          );
        })}
      </div>
      <p className="mt-3 text-[12px] leading-relaxed text-graphite">
        A plain-language summary, not legal advice. The upstream license text
        controls.
      </p>
    </section>
  );
}
