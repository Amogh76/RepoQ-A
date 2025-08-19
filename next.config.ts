// next.config.ts
import type { NextConfig } from "next";

/**
 * Keep this minimal: we just tell Next/Turbopack to transpile the
 * ESM bundle from @xenova/transformers for the browser.
 */
const nextConfig: NextConfig = {
  transpilePackages: ["@xenova/transformers"],
  // (Optional) helps some setups avoid node-polyfill lookups
  webpack: (config) => {
    if (!config.resolve) config.resolve = {};
    config.resolve.fallback = {
      ...(config.resolve.fallback || {}),
      fs: false,
      path: false,
      crypto: false,
      stream: false,
    };
    return config;
  },
};

export default nextConfig;
