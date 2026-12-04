import type { Metadata, Viewport } from "next";
import {
  Inter,
  JetBrains_Mono,
  Source_Serif_4,
} from "next/font/google";

import { Providers } from "@/components/providers";
import { SiteFooter } from "@/components/site-footer";
import { SiteHeader } from "@/components/site-header";

import "./globals.css";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
  display: "swap",
});

const jetbrains = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-jetbrains",
  display: "swap",
});

const sourceSerif = Source_Serif_4({
  subsets: ["latin"],
  variable: "--font-source-serif",
  display: "swap",
  weight: ["300", "400"],
});

export const metadata: Metadata = {
  title: {
    default: "VOIX — Face-conditioned voice research",
    template: "%s — VOIX",
  },
  description:
    "A research demo that maps a face image to a distribution of synthetic voices. Not impersonation. Not production.",
  openGraph: {
    title: "VOIX — Face-conditioned voice research",
    description:
      "One face maps to a distribution of synthetic voice candidates. A research demo, not an identity match.",
    type: "website",
  },
};

export const viewport: Viewport = {
  themeColor: "#faf9f6",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html
      lang="en"
      className={`${inter.variable} ${jetbrains.variable} ${sourceSerif.variable}`}
    >
      <body className="min-h-screen bg-canvas-cream text-ink antialiased">
        <Providers>
          <SiteHeader />
          {children}
          <SiteFooter />
        </Providers>
      </body>
    </html>
  );
}
