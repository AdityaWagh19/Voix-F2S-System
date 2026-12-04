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
          <p className="label-mono">{label}</p>
          <h1 className="display-lg mt-6 max-w-[760px]">{title}</h1>
          {description ? (
            <div className="mt-6 max-w-[540px] text-body text-iron">
              {description}
            </div>
          ) : null}
        </div>
        {aside ? <div className="lg:justify-self-end">{aside}</div> : null}
      </div>
    </section>
  );
}
