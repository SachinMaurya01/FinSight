import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // The API-key rule: no browser-visible config values are
  // needed; FINSIGHT_* variables are read server-side in Route Handlers only.
  reactStrictMode: true,
};

export default nextConfig;
