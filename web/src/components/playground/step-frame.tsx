export function StepFrame({
  index,
  label,
  title,
  description,
  aside,
  children,
  footer,
}: {
  index: string;
  label: string;
  title: React.ReactNode;
  description: React.ReactNode;
  aside?: React.ReactNode;
  children: React.ReactNode;
  footer?: React.ReactNode;
}) {
  return (
    <section className="mt-6 scroll-mt-8 border border-hairline bg-white">
      <div className="grid lg:grid-cols-[minmax(0,0.78fr)_minmax(0,1.22fr)]">
        <div className="border-b border-hairline p-6 sm:p-8 lg:border-b-0 lg:border-r">
          <p className="eyebrow">
            {index} / {label}
          </p>
          <h2 className="display-md mt-5 max-w-[380px]">{title}</h2>
          <p className="mt-4 max-w-[380px] text-body leading-relaxed text-iron">
            {description}
          </p>
          {aside}
        </div>
        <div className="min-w-0 p-6 sm:p-8">{children}</div>
      </div>
      {footer ? (
        <div className="flex flex-col-reverse gap-3 border-t border-hairline px-6 py-4 sm:flex-row sm:items-center sm:justify-between sm:px-8">
          {footer}
        </div>
      ) : null}
    </section>
  );
}
