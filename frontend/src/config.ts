import { Capacitor } from "@capacitor/core";

const configuredBaseUrl = (import.meta.env.VITE_API_BASE_URL || "").trim().replace(/\/+$/, "");

export function getApiBaseUrl(): string {
  if (Capacitor.isNativePlatform()) {
    if (!configuredBaseUrl) {
      throw new Error(
        "Backend API URL is not configured for this mobile build. Rebuild with VITE_API_BASE_URL set to your Voxora server address."
      );
    }
    return configuredBaseUrl;
  }

  if (typeof window !== "undefined") {
    const host = window.location.hostname;
    const port = window.location.port;
    if ((host === "localhost" || host === "127.0.0.1") && port !== "8000") {
      return import.meta.env.DEV ? "" : "http://127.0.0.1:8000";
    }
    if (port === "8000") {
      return "";
    }
  }

  return configuredBaseUrl;
}

export function buildApiUrl(path: string): string {
  const base = getApiBaseUrl();
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  return `${base}${normalizedPath}`;
}

export const RECORDING_DURATION_SECONDS = 30;
export const UPLOAD_TIMEOUT_MS = 45000;
