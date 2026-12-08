// Entry point of the popup page (index.html): renders <Popup /> into #root.

// The popup's fonts, bundled with the extension (Latin letters only, just the weights used):
// Big Shoulders Display for the RealEye name, Plus Jakarta Sans for headings, Outfit for
// buttons, Nunito Sans for everything else.
import "@fontsource/big-shoulders-display/latin-800";
import "@fontsource/plus-jakarta-sans/latin-700";
import "@fontsource/outfit/latin-600";
import "@fontsource/nunito-sans/latin-400";
import "@fontsource/nunito-sans/latin-600";
import "@fontsource/nunito-sans/latin-700";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import Popup from "./Popup";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Popup />
  </StrictMode>,
);
