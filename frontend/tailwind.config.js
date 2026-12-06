/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        bg: "#09131b",
        surface: "#101f2a",
        card: "#142632",
        "card-raised": "#192f3c",
        text: "#edf7f7",
        muted: "#9bb0b8",
        line: "#29414d",
        accent: {
          DEFAULT: "#67e0c5",
          strong: "#34c9ad",
          ink: "#07221f",
        },
        danger: "#ff7180",
        warn: "#d8a34c",
        user: "#1b8f80",
        risk: {
          emergency: "#9d3043",
          soon: "#8b5123",
          doctor: "#66551c",
          self: "#244d49",
        },
      },
      fontFamily: {
        sans: ['"DM Sans"', "system-ui", "-apple-system", '"Segoe UI"', "sans-serif"],
        display: ["Manrope", '"DM Sans"', "sans-serif"],
      },
      boxShadow: {
        card: "0 18px 50px rgba(0, 0, 0, .18)",
        msg: "0 8px 25px rgba(0, 0, 0, .08)",
      },
      animation: {
        "message-in": "messageIn .22s ease-out both",
        "typing-pulse": "typingPulse 1s infinite alternate",
      },
      keyframes: {
        messageIn: {
          from: { opacity: "0", transform: "translateY(5px)" },
          to: { opacity: "1", transform: "translateY(0)" },
        },
        typingPulse: {
          to: { opacity: ".25" },
        },
      },
    },
  },
  plugins: [require("@tailwindcss/typography")],
};
