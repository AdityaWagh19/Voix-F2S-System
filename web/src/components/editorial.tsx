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
    <p className={cn("label-mono", className)}>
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
      <div>
        <SectionLabel index={index}>{label}</SectionLabel>
        <h2 className="display-md mt-5 max-w-[680px]">{title}</h2>
      </div>
      {description ? (
        <div className="max-w-[440px] text-body text-iron lg:justify-self-end">
          {description}
        </div>
      ) : null}
    </div>
  );
}

export function MonoTag({
  children,
  className,
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 border border-hairline px-2 py-1 font-mono text-[10px] uppercase leading-none tracking-[1.1px] text-graphite",
        className,
      )}
    >
      {children}
    </span>
  );
}
