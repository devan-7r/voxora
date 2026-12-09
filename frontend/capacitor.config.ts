import type { CapacitorConfig } from "@capacitor/cli";

const config: CapacitorConfig = {
  appId: "com.vocalhealth.ai",
  appName: "Voxora",
  webDir: "dist",
  android: {
    allowMixedContent: true,
  },
  plugins: {
    StatusBar: {
      overlaysWebView: false,
      style: "DARK",
      backgroundColor: "#F2F4F7",
    },
  },
};

export default config;
