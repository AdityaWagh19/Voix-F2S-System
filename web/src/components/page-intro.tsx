import { Reveal } from "@/components/motion/reveal";
import { cn } from "@/lib/utils";

export function PageIntro({
  label,
  title,
  description,
  aside,
  className,
}: {
  label: string;
  title: React.ReactNode;
  description?: React.ReactNode;
  aside?: React.ReactNode;
  className?: string;
}) {
  return (
    <section
      className={cn(
        "container-page pb-10 pt-16 lg:pb-14 lg:pt-24",
        className,
      )}
    >
      <div className="grid gap-10 lg:grid-cols-[1.35fr_0.65fr] lg:items-end">
        <div>
          <Reveal>
            <p className="eyebrow">{label}</p>
            <h1 className="display-lg mt-6 max-w-[760px]">{title}</h1>
          </Reveal>
          {description ? (
            <Reveal delay={0.1}>
              <div className="mt-6 max-w-[540px] text-body text-slate">
                {description}
              </div>
            </Reveal>
          ) : null}
        </div>
        {aside ? (
          <Reveal className="lg:justify-self-end" delay={0.16}>
            {aside}
          </Reveal>
        ) : null}
      </div>
    </section>
  );
}
