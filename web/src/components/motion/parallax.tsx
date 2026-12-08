"use client";

import { useRef, type ReactNode } from "react";
import { motion, useReducedMotion, useScroll, useTransform } from "motion/react";

export function Parallax({
  children,
  className,
  distance = 32,
}: {
  children: ReactNode;
  className?: string;
  distance?: number;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const reduce = useReducedMotion();
  const { scrollYProgress } = useScroll({
    target: ref,
    offset: ["start end", "end start"],
  });
  const y = useTransform(scrollYProgress, [0, 1], [distance, -distance]);
  const scale = useTransform(
    scrollYProgress,
    [0, 0.22, 0.78, 1],
    [0.975, 1, 1, 0.975],
  );

  return (
    <motion.div
      ref={ref}
      className={className}
      style={reduce ? undefined : { y, scale }}
    >
      {children}
    </motion.div>
  );
}
