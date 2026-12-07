import type { Metadata, Viewport } from "next";
import { Inter } from "next/font/google";

import { ScrollProgress } from "@/components/motion/scroll-progress";
import { Providers } from "@/components/providers";
import { SiteFooter } from "@/components/site-footer";
import { SiteHeader } from "@/components/site-header";

import "./globals.css";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
  display: "swap",
});

export const metadata: Metadata = {
  title: {
    default: "VOIX: Face-conditioned voice research",
    template: "%s | VOIX",
  },
  description:
    "VOIX is a research demo that turns a face image into a small range of synthetic voices. It is not an identity match, not impersonation, and not production software.",
  openGraph: {
    title: "VOIX: Face-conditioned voice research",
    description:
      "A face is a hint. VOIX creates a small range of synthetic voices. A research demo, not an identity match.",
    type: "website",
  },
};

export const viewport: Viewport = {
  themeColor: "#ffffff",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en" className={inter.variable}>
      <body className="min-h-screen bg-white text-carbon antialiased">
        <Providers>
          <ScrollProgress />
          <SiteHeader />
          {children}
          <SiteFooter />
        </Providers>
      </body>
    </html>
  );
}
