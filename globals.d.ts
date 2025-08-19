// globals.d.ts
export {};

// (A) Accept any jsDelivr ESM URL (covers the exact path too)
declare module "https://cdn.jsdelivr.net/*" {
  export const pipeline: (task: string, model: string, opts?: unknown) => Promise<unknown>;
  const _default: { pipeline?: typeof pipeline } | unknown;
  export default _default;
}

// (B) Writable, minimal process/global on Window
declare global {
  interface Window {
    process?: { env?: Record<string, string> };
    global?: Window & typeof globalThis;

    // (C) UMD global exposed by the CDN bundle
    transformers?: {
      pipeline: (task: string, model: string, opts?: unknown) => Promise<unknown>;
    };
  }
}
