/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "BlinkMacSystemFont", "Segoe UI", "sans-serif"],
      },
      colors: {
        clinical: {
          bg: "#f0f7ff",
          card: "#ffffff",
          teal: "#0f766e",
          cyan: "#0891b2",
          sky: "#0284c7",
        },
      },
    },
  },
  plugins: [],
};
