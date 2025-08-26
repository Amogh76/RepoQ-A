import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import Script from "next/script";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "AskRepoQ&A",
  description: "Ask Questions about my Repository",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className={`${geistSans.variable} ${geistMono.variable} antialiased`}>
        {/* Polyfill: some libs expect Node globals in the browser */}
        <Script id="process-polyfill" strategy="beforeInteractive">
          {`
            (function () {
              // minimal process/env + global shim
              if (typeof window !== 'undefined') {
                // @ts-ignore
                window.process = window.process || { env: {} };
                // some libs also check "global"
                // @ts-ignore
                window.global = window.global || window;
              }
            })();
          `}
        </Script>

        {children}
      </body>
    </html>
  );
}
