import type { Metadata } from "next";
import "./globals.css";
import React from "react";
export const metadata: Metadata = {title: 'Roadguard | Traffic Intelligence', description: 'Traffic Analysis and Road safety analysis' };
export default function RootLayout ({children} : Readonly<{children: React.ReactNode}>) {
  return <html lang="en"><body>{children}</body></html>;
}