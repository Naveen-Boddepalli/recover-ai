import type { NextConfig } from "next";

const API = process.env.RECOVERAI_API ?? "http://127.0.0.1:8000";

const nextConfig: NextConfig = {
  // The browser talks to /api/* on this origin and Next proxies to FastAPI, so
  // client components need no CORS preflight and no API base URL baked into
  // the bundle. One origin in dev, one origin behind a reverse proxy in prod.
  async rewrites() {
    return [{ source: "/api/:path*", destination: `${API}/api/:path*` }];
  },
};

export default nextConfig;
