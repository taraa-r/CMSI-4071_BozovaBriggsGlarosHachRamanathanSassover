// Entry point of the popup page (index.html): renders <Popup /> into #root.

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import Popup from "./Popup";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Popup />
  </StrictMode>,
);
