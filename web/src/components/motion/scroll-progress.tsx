"use client";

import { motion, useReducedMotion, useScroll, useSpring, useTransform } from "motion/react";

export function ScrollProgress() {
  const reduce = useReducedMotion();
  const { scrollYProgress } = useScroll();
  const smooth = useSpring(scrollYProgress, {
    stiffness: 160,
    damping: 32,
    mass: 0.35,
  });
  const opacity = useTransform(scrollYProgress, [0, 0.012, 1], [0, 1, 1]);

  return (
    <motion.div
      aria-hidden="true"
      className="pointer-events-none fixed inset-x-0 top-0 z-[70] h-[2px] origin-left bg-electric-blue"
      style={{
        scaleX: reduce ? scrollYProgress : smooth,
        opacity,
      }}
    />
  );
}
