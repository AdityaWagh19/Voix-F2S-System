"use client";

import { useEffect, useRef } from "react";
import { useReducedMotion } from "motion/react";

export function FieldBackdrop() {
  const reduce = useReducedMotion();
  const rootRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (reduce) return;

    let frame = 0;
    let pointerX = 0;
    let pointerY = 0;

    function apply() {
      frame = 0;
      rootRef.current?.style.setProperty("--field-x", pointerX.toFixed(3));
      rootRef.current?.style.setProperty("--field-y", pointerY.toFixed(3));
    }

    function onPointerMove(event: PointerEvent) {
      pointerX = event.clientX / Math.max(1, window.innerWidth) - 0.5;
      pointerY = event.clientY / Math.max(1, window.innerHeight) - 0.5;
      if (!frame) frame = window.requestAnimationFrame(apply);
    }

    window.addEventListener("pointermove", onPointerMove, { passive: true });
    return () => {
      window.removeEventListener("pointermove", onPointerMove);
      if (frame) window.cancelAnimationFrame(frame);
    };
  }, [reduce]);

  return (
    <div
      ref={rootRef}
      aria-hidden="true"
      className="pointer-events-none absolute inset-x-0 top-0 -z-10 h-[900px] overflow-hidden"
    >
      <div
        className="absolute -right-48 -top-40 h-[620px] w-[620px] will-change-transform sm:-right-32 sm:-top-48"
        style={{
          transform:
            "translate3d(calc(var(--field-x, 0) * -22px), calc(var(--field-y, 0) * -16px), 0)",
        }}
      >
        <svg
          viewBox="0 0 600 600"
          className="blob-drift size-full text-electric-violet opacity-90"
        >
          <g fill="none" stroke="currentColor" strokeWidth="0.9">
            <path
              d="M 6 -186 C 116 -176 196 -96 184 6 C 172 108 96 206 -8 194 C -112 182 -202 96 -188 -6 C -174 -108 -104 -196 6 -186 Z"
              strokeOpacity="0.3"
            />
            <path
              d="M 0 -200 C 130 -190 220 -90 200 10 C 180 110 80 210 -20 200 C -140 190 -220 80 -200 -30 C -180 -140 -110 -210 0 -200 Z"
              strokeOpacity="0.16"
              transform="scale(1.08)"
            />
            <path
              d="M 16 -168 C 104 -158 176 -84 166 4 C 156 92 88 184 -6 174 C -100 164 -180 86 -170 -4 C -160 -94 -94 -178 16 -168 Z"
              strokeOpacity="0.09"
              transform="scale(0.92)"
            />
            <ellipse
              cx="0"
              cy="0"
              rx="226"
              ry="92"
              strokeOpacity="0.15"
              transform="rotate(-18)"
              strokeDasharray="2 6"
            />
          </g>

          <g fill="currentColor" opacity="0.38">
            <circle cx="-148" cy="-74" r="1.2" />
            <circle cx="-118" cy="-122" r="0.9" />
            <circle cx="-64" cy="-164" r="1.1" />
            <circle cx="14" cy="-182" r="0.8" />
            <circle cx="86" cy="-158" r="1.2" />
            <circle cx="142" cy="-112" r="0.9" />
            <circle cx="178" cy="-42" r="1.1" />
            <circle cx="184" cy="34" r="0.8" />
            <circle cx="156" cy="104" r="1.2" />
            <circle cx="102" cy="158" r="0.9" />
            <circle cx="30" cy="188" r="1.1" />
            <circle cx="-46" cy="184" r="0.8" />
            <circle cx="-116" cy="154" r="1.1" />
            <circle cx="-166" cy="96" r="0.9" />
            <circle cx="-192" cy="20" r="1.2" />
            <circle cx="-184" cy="-58" r="0.8" />
          </g>
        </svg>
      </div>

      <div
        className="absolute -left-36 top-[430px] h-[320px] w-[320px] will-change-transform"
        style={{
          transform:
            "translate3d(calc(var(--field-x, 0) * 16px), calc(var(--field-y, 0) * 12px), 0)",
        }}
      >
        <svg
          viewBox="0 0 320 320"
          className="blob-drift size-full text-electric-violet opacity-70"
          style={{ animationDuration: "36s", animationDelay: "-8s" }}
        >
          <g fill="none" stroke="currentColor" strokeWidth="0.8">
            <path
              d="M 4 -102 C 66 -96 108 -52 100 8 C 92 68 50 112 -6 106 C -62 100 -110 52 -102 -6 C -94 -64 -58 -108 4 -102 Z"
              strokeOpacity="0.24"
            />
            <path
              d="M 0 -112 C 72 -106 122 -48 112 8 C 102 64 44 120 -10 112 C -76 104 -124 44 -112 -14 C -100 -72 -60 -118 0 -112 Z"
              strokeOpacity="0.12"
              transform="scale(1.1)"
            />
          </g>
          <circle cx="0" cy="0" r="2" fill="currentColor" opacity="0.5" />
        </svg>
      </div>

      <div
        className="absolute right-[6%] top-[360px] hidden h-[280px] w-[280px] will-change-transform lg:block"
        style={{
          transform:
            "translate3d(calc(var(--field-x, 0) * 26px), calc(var(--field-y, 0) * 18px), 0)",
        }}
      >
        <svg
          viewBox="0 0 280 280"
          className="preset-orbit size-full text-electric-violet opacity-60 [animation-duration:64s]"
        >
          <g
            fill="none"
            stroke="currentColor"
            strokeWidth="0.7"
            strokeOpacity="0.28"
          >
            <circle cx="140" cy="140" r="82" />
            <ellipse cx="140" cy="140" rx="82" ry="30" />
            <ellipse cx="140" cy="140" rx="82" ry="55" />
            <ellipse cx="140" cy="140" rx="30" ry="82" />
            <ellipse cx="140" cy="140" rx="55" ry="82" />
          </g>
          <circle cx="140" cy="58" r="2" fill="currentColor" fillOpacity="0.55" />
          <circle cx="140" cy="222" r="1.5" fill="currentColor" fillOpacity="0.3" />
        </svg>
      </div>

      <svg
        aria-hidden="true"
        className="absolute inset-0 size-full text-ink/[0.075]"
      >
        <defs>
          <pattern
            id="playground-dot-grid"
            width="34"
            height="34"
            patternUnits="userSpaceOnUse"
          >
            <circle cx="1" cy="1" r="0.8" fill="currentColor" />
          </pattern>
        </defs>
        <rect width="100%" height="100%" fill="url(#playground-dot-grid)" />
      </svg>
    </div>
  );
}
