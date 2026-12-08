"use client";

import type { ReactNode } from "react";
import { motion, useReducedMotion, type Variants } from "motion/react";

import { cn } from "@/lib/utils";

const EASE = [0.16, 1, 0.3, 1] as const;

export function Reveal({
  children,
  className,
  delay = 0,
  y = 18,
  once = true,
}: {
  children: ReactNode;
  className?: string;
  delay?: number;
  y?: number;
  once?: boolean;
}) {
  const reduce = useReducedMotion();

  return (
    <motion.div
      className={className}
      initial={
        reduce === false
          ? { opacity: 0, y, scale: 0.99, filter: "blur(10px)" }
          : false
      }
      whileInView={{ opacity: 1, y: 0, scale: 1, filter: "blur(0px)" }}
      viewport={{ once, margin: "0px 0px -10% 0px" }}
      transition={
        reduce ? { duration: 0 } : { duration: 0.8, delay, ease: EASE }
      }
    >
      {children}
    </motion.div>
  );
}

export function LineReveal({
  children,
  className,
  delay = 0,
}: {
  children: ReactNode;
  className?: string;
  delay?: number;
}) {
  const reduce = useReducedMotion();

  return (
    <span
      className={cn(
        "-mb-[0.08em] block overflow-hidden pb-[0.08em]",
        className,
      )}
    >
      <motion.span
        className="block"
        initial={reduce === false ? { y: "115%" } : false}
        animate={{ y: "0%" }}
        transition={
          reduce ? { duration: 0 } : { duration: 0.9, delay, ease: EASE }
        }
      >
        {children}
      </motion.span>
    </span>
  );
}

export function Stagger({
  children,
  className,
  delay = 0,
  once = true,
}: {
  children: ReactNode;
  className?: string;
  delay?: number;
  once?: boolean;
}) {
  const reduce = useReducedMotion();

  return (
    <motion.div
      className={className}
      initial={reduce === false ? "hidden" : false}
      whileInView="show"
      viewport={{ once, margin: "0px 0px -8% 0px" }}
      variants={{
        hidden: {},
        show: {
          transition: {
            staggerChildren: reduce ? 0 : 0.08,
            delayChildren: reduce ? 0 : delay,
          },
        },
      }}
    >
      {children}
    </motion.div>
  );
}

export function StaggerItem({
  children,
  className,
}: {
  children: ReactNode;
  className?: string;
}) {
  const reduce = useReducedMotion();
  const variants: Variants = {
    hidden: { y: 22, scale: 0.985 },
    show: {
      y: 0,
      scale: 1,
      transition: { duration: reduce ? 0 : 0.75, ease: EASE },
    },
  };

  return (
    <motion.div variants={variants} className={className}>
      {children}
    </motion.div>
  );
}
