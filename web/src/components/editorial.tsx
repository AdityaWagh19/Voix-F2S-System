import { Reveal } from "@/components/motion/reveal";
import { cn } from "@/lib/utils";

export function SectionLabel({
  index,
  children,
  className,
}: {
  index?: string;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <p className={cn("eyebrow", className)}>
      {index ? `${index} / ` : null}
      {children}
    </p>
  );
}

export function SectionIntro({
  index,
  label,
  title,
  description,
  className,
}: {
  index: string;
  label: string;
  title: React.ReactNode;
  description?: React.ReactNode;
  className?: string;
}) {
  return (
    <div
      className={cn(
        "grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,420px)] lg:items-end lg:gap-16",
        className,
      )}
    >
      <Reveal>
        <SectionLabel index={index}>{label}</SectionLabel>
        <h2 className="display-md mt-5 max-w-[680px]">{title}</h2>
      </Reveal>
      {description ? (
        <Reveal
          className="max-w-[440px] text-body text-slate lg:justify-self-end"
          delay={0.1}
        >
          {description}
        </Reveal>
      ) : null}
    </div>
  );
}

export function MetaTag({
  children,
  className,
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 border border-mist px-2 py-1 text-[11px] font-medium uppercase leading-none tracking-[0.06em] text-slate",
        className,
      )}
    >
      {children}
    </span>
  );
}
