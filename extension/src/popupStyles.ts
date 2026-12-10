// All of the popup's CSS. Popup.tsx puts it in a <style> tag.

export const popupStyles = `
  :root {
    color-scheme: light;
    /* Nunito Sans is the body font; the fonts are bundled in main.tsx. */
    font-family: "Nunito Sans", system-ui, sans-serif;
    background: #eef2f8;
  }

  * { box-sizing: border-box; }

  html,
  body,
  #root {
    width: 400px;
    max-width: 400px;
  }

  html,
  body {
    margin: 0;
    min-width: 400px;
    min-height: 420px;
    max-height: 600px;
    overflow-x: hidden;
  }

  body {
    background: #eef2f8;
    /* Chrome's own style for extension pages sets the body font to the system font, which
       would override the font set on :root, so the body font is set here too. */
    font-family: "Nunito Sans", system-ui, sans-serif;
  }

  #root {
    min-height: 420px;
    max-height: 600px;
    overflow-x: hidden;
    overflow-y: auto;
    background: linear-gradient(180deg, #f4f7fc 0%, #e9eef6 100%);
  }

  .popup-shell {
    width: 400px;
    min-height: 480px;
    max-height: 520px;
    overflow-x: hidden;
    overflow-y: auto;
    padding: 18px 12px 12px;
    color: #12263f;
    /* A light blue wash at the top, behind the header, fading out by where the card starts. */
    background:
      linear-gradient(180deg, rgba(29, 94, 240, 0.19) 0px, rgba(29, 94, 240, 0.08) 70px, rgba(29, 94, 240, 0) 120px),
      linear-gradient(180deg, #f4f7fc 0%, #e9eef6 100%);
  }

  .topbar {
    display: flex;
    align-items: center;
    justify-content: space-between; /* logo on the left, Help on the right */
    gap: 12px;
    min-height: 52px;
    margin-bottom: 16px;
  }

  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
  }

  /* The logo is a dark blue line icon on a soft light blue tile with a pale blue outline and
     no shadow, so it stays quiet and does not look like a button. */
  .brand-mark {
    width: 44px;
    height: 44px;
    border-radius: 12px;
    display: grid;
    place-items: center;
    background: #e6efff;
    border: 1.5px solid #c5d6f5;
    color: #1a3d8f;
  }

  .brand-mark svg {
    width: 30px;
    height: 30px;
    display: block;
  }

  .brand-copy {
    display: flex;
    flex-direction: column;
  }

  /* Small uppercase label above the RealEye name. */
  .eyebrow {
    margin-bottom: 2px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #5b6f8a;
  }

  .brand-copy h1 {
    margin: 0;
    font-size: 23px;
    line-height: 1.2;
    letter-spacing: -0.03em;
    color: #13283f;
  }

  .pill {
    border: 1px solid rgba(29, 94, 240, 0.18);
    background: rgba(29, 94, 240, 0.06);
    color: #184dbd;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    border-radius: 999px;
    padding: 6px 8px;
  }

  .hero-card,
  .summary-card,
  .state-card,
  .result-card,
  .error-card {
    /* Solid white on the blue-gray page, with a soft two-layer shadow so the card sits on it. */
    background: #ffffff;
    border: 1px solid rgba(18, 38, 63, 0.07);
    border-radius: 16px;
    box-shadow: 0 1px 2px rgba(15, 33, 52, 0.04), 0 8px 24px rgba(15, 33, 52, 0.08);
  }

  .hero-card {
    padding: 18px;
    margin-bottom: 8px;
  }

  .hero-card h2 {
    margin: 0 0 16px; /* no browser top margin, so the space above matches the space below */
    font-size: 21px;
  }

  .hero-card p,
  .hero-card .info-banner {
    display: none;
  }

  .mode-list {
    display: grid; /* without this the gap below is ignored and the options touch */
    gap: 12px;
    margin-top: 0;
  }

  .mode-option {
    min-height: 84px;
    height: 84px;
    padding: 8px 10px;
    width: 100%;
    text-align: left;
    border: 2px solid #dbe3ee;
    background: #ffffff;
    border-radius: 18px;
    cursor: pointer;
    color: #17304c;
    transition: border-color 0.15s ease, box-shadow 0.15s ease, background-color 0.15s ease;
  }

  /* Hovering an option that isn't chosen: blue outline and a light blue fill. */
  .mode-option:hover:not(.selected) {
    border-color: #8fb0f5;
    background: #f5f8ff;
    box-shadow: 0 4px 12px rgba(29, 94, 240, 0.12);
  }

  /* The chosen option: solid blue outline, blue fill and blue icon. */
  .mode-option.selected {
    border-color: #1d5ef0;
    background: #eaf1ff;
    box-shadow: 0 0 0 3px rgba(29, 94, 240, 0.18);
  }

  .mode-option.selected .mode-icon {
    background: #1d5ef0;
    color: #ffffff;
  }

  .mode-title {
    font-size: 17px;
    display: block;
    font-weight: 700;
    letter-spacing: -0.01em;
    margin-bottom: 4px;
  }

  .mode-description {
    font-size: 14px;
    line-height: 1.35;
    display: block;
    color: #5d6f84;
  }

  .info-banner {
    margin-top: 12px;
    padding: 10px 12px;
    border-radius: 10px;
    background: #edf4ff;
    border: 1px solid rgba(29, 94, 240, 0.1);
    color: #214e9f;
    font-size: 11px;
    line-height: 1.5;
    font-weight: 600;
  }

  .action-button,
  .secondary-button,
  .pagination-button,
  .text-button {
    min-height: 44px;
    font-size: 15px;
    border: none;
    border-radius: 18px;
    padding: 12px 14px;
    cursor: pointer;
    transition: background 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease,
      filter 0.15s ease, transform 0.1s ease, opacity 0.15s ease;
  }

  .action-button {
    background: linear-gradient(135deg, #0f2f6a 0%, #1d5ef0 100%);
    color: white;
    box-shadow: 0 10px 20px rgba(29, 94, 240, 0.25);
  }

  /* White, like the Help button, so every secondary button looks the same. */
  .secondary-button {
    background: #ffffff;
    color: #193d63;
    border: 2px solid #c9d6e8;
  }

  /* Hover: the main button gets brighter with a stronger glow; the other turns blue. */
  .action-button:hover:not(:disabled) {
    filter: brightness(1.15);
    box-shadow: 0 12px 26px rgba(29, 94, 240, 0.45);
  }

  .secondary-button:hover:not(:disabled) {
    background: #dbe7ff;
    border-color: #1d5ef0;
    color: #0f2f6a;
  }

  /* Pressing a button shrinks it slightly, so the click is felt. */
  .action-button:active:not(:disabled),
  .secondary-button:active:not(:disabled) {
    transform: scale(0.97);
  }

  .action-button:disabled,
  .secondary-button:disabled {
    opacity: 0.75;
    cursor: wait;
  }

  .scanning-card,
  .error-card {
    margin-top: 12px;
    padding: 10px;
  }

  .status-row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 8px;
  }

  .spinner {
    width: 16px;
    height: 16px;
    border-radius: 50%;
    border: 2px solid rgba(29, 94, 240, 0.24);
    border-top-color: #1d5ef0;
    animation: spin 0.8s linear infinite;
  }

  @keyframes spin {
    to { transform: rotate(360deg); }
  }

  .status-copy {
    margin: 0;
    font-size: 13px;
    font-weight: 600;
    color: #1a3553;
  }

  /* The note under "Scanning in progress...", with room before the Cancel button. */
  .scanning-card .microcopy {
    margin: 0 0 14px;
  }

  .microcopy {
    margin: 0;
    font-size: 12px;
    line-height: 1.5;
    color: #5d6f84;
  }

  /* The quiet note under the home card. */
  .home-note {
    margin: 14px 0 0;
    text-align: center;
    font-size: 12px;
    line-height: 1.5;
    color: #6a7d93;
  }

  .error-card {
    border-color: rgba(181, 42, 42, 0.12);
    background: rgba(255, 249, 249, 0.9);
    margin-top: 12px;
  }

  /* A problem with part of a finished scan, between the summary and the results. The summary
     card's bottom margin gives the space above it. */
  .error-card.results-notice {
    margin: 0 0 10px;
  }

  .error-title {
    display: flex;
    align-items: center;
    gap: 8px;
    margin: 0 0 8px;
    font-size: 13px;
    font-weight: 700;
    color: #8b2a2a;
  }

  .error-card p {
    margin: 0;
    font-size: 12px;
    line-height: 1.5;
    color: #6d2d2d;
  }

  .results-wrap {
    margin-top: 12px;
  }

  .summary-card {
    padding: 10px;
    margin-bottom: 10px;
  }

  .summary-title {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 12px;
  }

  .summary-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 8px;
  }

  .summary-stat {
    padding: 8px 10px;
    border-radius: 10px;
    background: #f2f6fb;
    border: 1px solid rgba(18, 38, 63, 0.06);
  }

  .summary-stat strong {
    display: block;
    font-size: 15px;
    line-height: 1.1;
    color: #162d4b;
  }

  .summary-stat span {
    display: block;
    margin-top: 4px;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: #557089;
  }

  .result-list {
    display: flex;
    flex-direction: column;
    gap: 8px;
    margin: 0;
    padding: 0;
    list-style: none;
  }

  .result-card {
    padding: 10px 10px 8px;
  }

  .scan-actions {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
    margin-top: 16px;
  }

  .image-result-preview {
    display: flex;
    align-items: center;
    gap: 10px;
  }

  .scan-thumbnail {
    flex: 0 0 64px;
    width: 64px;
    height: 48px;
    object-fit: contain;
    border-radius: 6px;
    background: #edf0f3;
  }

  .thumbnail-placeholder {
    display: grid;
    place-items: center;
    color: #44556a;
    font-size: 12px;
    text-align: center;
  }

  .image-result-name {
    overflow-wrap: anywhere;
  }

  .image-result-preview .microcopy,
  .result-explanation {
    margin: 4px 0;
    font-size: 14px;
    line-height: 1.35;
    color: #405671;
  }

  .result-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 8px;
  }

  .badge {
    gap: 7px; /* room between the icon and the label */
    display: inline-flex;
    align-items: center;
    justify-content: center;
    border-radius: 999px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    padding: 5px 8px;
    border: 1px solid transparent;
  }

  .badge.skipped {
    background: rgba(86, 99, 112, 0.08);
    border-color: rgba(86, 99, 112, 0.14);
    color: #44556a;
  }

  .confidence {
    font-size: 10px;
    font-weight: 700;
    line-height: 1.2;
    color: #405671;
    text-align: right;
  }

  .meter {
    margin-top: 8px;
    width: 100%;
    height: 7px;
    border-radius: 999px;
    background: #eaf0f5;
    overflow: hidden;
  }

  .meter > span {
    display: block;
    height: 100%;
    border-radius: inherit;
    background: linear-gradient(90deg, #1d5ef0 0%, #7dd4ff 100%);
  }

  .snippet {
    margin: 0;
    font-size: 11px;
    line-height: 1.5;
    color: #4d6280;
    display: -webkit-box;
    -webkit-box-orient: vertical;
    -webkit-line-clamp: 2;
    overflow: hidden;
  }

  .meta {
    margin-top: 8px;
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
  }

  .tag {
    display: inline-flex;
    align-items: center;
    padding: 5px 12px;
    border-radius: 999px;
    font-size: 9px;
    line-height: 1.1;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    background: #edf4ff;
    color: #2f5a9c;
  }

  .tag.neutral {
    background: #edf4ff;
    color: #2f5a9c;
  }

  .disclaimer {
    margin-top: 10px;
    padding-top: 8px;
    border-top: 1px solid rgba(18, 38, 63, 0.08);
    font-size: 10px;
    line-height: 1.5;
    color: #58708a;
  }

  /* Equal side columns, so "Showing x–y of n" sits in the middle of the row even though
     Previous is wider than Next. A side column never gets narrower than its button; in a narrow
     popup the label wraps instead of overlapping. */
  .pagination {
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    align-items: center;
    gap: 8px;
    margin-top: 10px;
  }

  .pagination > :first-child {
    justify-self: start;
  }

  .pagination > :last-child {
    justify-self: end;
  }

  /* Previous / Next look like the other secondary buttons (.secondary-button), a little smaller,
     with corners scaled down to keep the Scan buttons' shape (18px on 47px). On the first or last
     page the unavailable one fades out instead. */
  .secondary-button.pagination-button {
    min-height: 42px;
    padding: 10px 16px;
    font-size: 14px;
    border-radius: 15px;
  }

  .secondary-button.pagination-button:disabled {
    opacity: 0.45;
    cursor: not-allowed;
  }

  .pagination-count {
    text-align: center;
    font-size: 10px;
    font-weight: 700;
    color: #58708a;
  }


  button, [role="button"] {
    min-height: 44px;
  }

  button:focus-visible, [href]:focus-visible, [tabindex]:focus-visible {
    outline: 3px solid #ffbf47;
    outline-offset: 3px;
  }

  /* Help shares the secondary buttons' outline, hover and press, but is a white oval pill. */
  .help-button {
    min-width: 38px;
    min-height: 38px;
    padding: 0 16px;
    font-size: 14px;
    border: 2px solid #c9d6e8;
    border-radius: 999px;
    background: #ffffff;
    color: #193d63;
    font-weight: 700;
    cursor: pointer;
    transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease,
      transform 0.1s ease;
  }

  .help-button:hover {
    background: #dbe7ff;
    border-color: #1d5ef0;
    color: #0f2f6a;
  }

  .help-button:active {
    transform: scale(0.97);
  }

  .mode-option {
    min-height: 84px;
    height: 84px;
    padding: 8px 10px;
  }

  .mode-option-inner {
    display: grid;
    grid-template-columns: 40px 1fr;
    align-items: center;
    gap: 10px;
  }

  .mode-icon {
    width: 40px;
    height: 40px;
    display: grid;
    place-items: center;
    border-radius: 12px;
    background: #edf4ff;
    color: #17304c;
  }

  .mode-icon svg { width: 24px; height: 24px; }

  .mode-title { font-size: 17px; }
  .mode-description { font-size: 14px; line-height: 1.35; }

  .action-button, .secondary-button, .pagination-button {
    min-height: 44px;
    font-size: 15px;
  }

  .hero-card p, .microcopy, .error-card p, .snippet, .disclaimer,
  .pagination-count, .help-copy, .help-list, .help-terms {
    font-size: 16px;
  }

  .eyebrow, .pill, .badge, .confidence, .tag, .summary-stat span {
    font-size: 12px;
  }

  .summary-title h3 { font-size: 18px; }
  .status-copy { font-size: 18px; }

  .help-card {
    background: #ffffff;
    border: 1px solid rgba(18, 38, 63, 0.12);
    border-radius: 16px;
    padding: 14px;
  }

  .help-card h2 {
    margin: 0 0 12px;
    font-size: 24px;
  }

  .help-list {
    margin: 0;
    padding-left: 24px;
  }

  .help-list li {
    margin: 0 0 10px;
    line-height: 1.45;
  }

  .help-terms {
    display: grid;
    gap: 10px;
    margin: 12px 0;
  }

  .help-term {
    padding: 10px;
    border-radius: 10px;
    background: #f2f6fb;
  }

  .help-disclaimer {
    border-left: 4px solid #99621d;
    background: #fff8e8;
    padding: 10px;
    font-size: 16px;
    line-height: 1.45;
  }

  @media (max-width: 399px) {
    html,
    body,
    #root,
    .popup-shell { width: 100%; min-width: 0; max-width: 100%; }
    .popup-shell { padding: 18px 12px 12px; }
    .summary-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .tutorial-actions,
    .consent-actions { grid-template-columns: 1fr; }
  }

  .tutorial-card,
  .consent-card {
    background: #ffffff;
    border: 1px solid rgba(18, 38, 63, 0.12);
    border-radius: 16px;
    padding: 16px;
  }

  .tutorial-progress {
    margin: 0 0 8px;
    font-size: 16px;
    font-weight: 800;
    color: #214e9f;
  }

  .tutorial-card h2,
  .consent-card h2 {
    margin: 0 0 10px;
    font-size: 24px;
  }

  .tutorial-copy,
  .consent-card p {
    margin: 0 0 12px;
    font-size: 16px;
    line-height: 1.55;
    color: #405671;
  }

  .tutorial-progress-dots {
    display: flex;
    justify-content: center;
    gap: 8px;
    margin: 14px 0;
  }

  .tutorial-progress-dots span {
    width: 10px;
    height: 10px;
    border-radius: 999px;
    background: #ccd7e5;
  }

  .tutorial-progress-dots span.active {
    width: 28px;
    background: #1d5ef0;
  }

  .tutorial-actions,
  .consent-actions {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
  }

  .consent-actions {
    grid-template-columns: 1fr;
  }

  .text-button {
    width: 100%;
    min-height: 44px;
    margin-top: 8px;
    border: none;
    background: transparent;
    color: #214e9f;
    font-size: 16px;
    font-weight: 800;
    text-decoration: underline;
    cursor: pointer;
  }

  @media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
      scroll-behavior: auto !important;
      transition-duration: 0.01ms !important;
      animation-duration: 0.01ms !important;
      animation-iteration-count: 1 !important;
    }
  }

  .compact-layout {
    width: 400px;
  }

  .popup-shell {
    width: 400px;
    min-height: 480px;
    max-height: 520px;
    overflow-x: hidden;
    overflow-y: auto;
    padding: 18px 12px 12px;
  }

  #root {
    max-height: 520px;
  }

  .topbar {
    min-height: 52px;
    margin-bottom: 16px;
  }

  .brand-mark {
    width: 44px;
    height: 44px;
  }

  .brand-mark svg {
    width: 30px;
    height: 30px;
  }

  .eyebrow {
    font-size: 12px;
  }

  .brand-copy h1 {
    font-size: 23px;
  }

  .help-button {
    min-width: 38px;
    min-height: 38px;
    padding: 0 16px;
    font-size: 14px;
  }

  .hero-card {
    padding: 18px;
    margin-bottom: 8px;
  }

  .hero-card h2 {
    margin: 0 0 16px; /* no browser top margin, so the space above matches the space below */
    font-size: 21px;
  }

  .hero-card p,
  .hero-card .info-banner {
    display: none;
  }

  .mode-list {
    gap: 12px;
    margin-top: 0;
  }

  .mode-option {
    min-height: 84px;
    height: 84px;
    padding: 8px 10px;
  }

  .mode-option-inner {
    grid-template-columns: 40px 1fr;
    gap: 10px;
  }

  .mode-icon {
    width: 40px;
    height: 40px;
  }

  .mode-title {
    font-size: 17px;
  }

  .mode-description {
    font-size: 14px;
    line-height: 1.35;
  }

  .action-button,
  .secondary-button,
  .pagination-button,
  .text-button {
    min-height: 44px;
    font-size: 15px;
  }

  .tutorial-card,
  .consent-card,
  .help-card {
    max-height: 458px;
    overflow-y: auto;
    padding: 12px;
  }

  .tutorial-progress {
    margin-bottom: 4px;
    font-size: 14px;
  }

  .tutorial-card h2,
  .consent-card h2,
  .help-card h2 {
    margin-bottom: 14px; /* room between the Help heading and the first step */
    font-size: 21px;
  }

  .tutorial-copy,
  .consent-card p,
  .help-list,
  .help-disclaimer {
    font-size: 14px;
    line-height: 1.4;
  }

  .tutorial-progress-dots {
    margin: 8px 0;
  }

  .tutorial-actions,
  .consent-actions {
    gap: 8px;
  }

  .text-button {
    margin-top: 4px;
  }

  .summary-card,
  .result-card,
  .error-card,
  .scanning-card {
    padding: 10px;
  }

  /* Typography. Three fonts, each with one job:
     - Big Shoulders Display: the RealEye name only (tall, narrow and boxy).
     - Plus Jakarta Sans: headings and option names.
     - Outfit: button labels.
     - Nunito Sans: body text, labels and numbers (set on :root above). */
  button {
    font-family: inherit; /* buttons do not inherit the page font by default */
  }

  .brand-copy h1 {
    font-family: "Big Shoulders Display", "Arial Narrow", sans-serif;
    font-weight: 800;
    font-size: 32px;
    line-height: 1;
    letter-spacing: 0.01em;
  }

  h2,
  h3,
  .mode-title,
  .error-title {
    font-family: "Plus Jakarta Sans", system-ui, sans-serif;
    font-weight: 700;
    letter-spacing: -0.01em;
  }

  .action-button,
  .secondary-button,
  .pagination-button,
  .text-button,
  .help-button {
    font-family: "Outfit", system-ui, sans-serif;
    font-weight: 600;
  }

  /* Numbers line up when they change, e.g. "Model estimate 92.41%" and the summary counts. */
  .confidence,
  .summary-stat strong {
    font-variant-numeric: tabular-nums;
  }

  /* A small oval button that matches the Help button, used for Close on the results. */
  .pill-button {
    min-height: 38px;
    padding: 0 16px;
    font-size: 14px;
    border-radius: 999px;
  }

  .results-wrap .pill-button {
    margin-top: 14px; /* room between the note above and Close */
  }

  /* Results summary: a little room above the heading, a smaller gap down to the count boxes,
     and slightly more room under the boxes. The heading's browser margins are removed so
     these values are the real gaps. */
  .summary-card {
    padding: 14px 12px 16px;
  }

  .summary-title {
    margin-bottom: 12px;
  }

  .summary-title h3 {
    margin: 0;
  }

  /* The small caption under the estimate bar that names what produced the result. */
  .result-evidence {
    margin: 6px 0 0;
    font-size: 12px;
    color: #6a7d93;
  }

  /* A little space between the "Model estimate" label and the explanation under it. */
  .result-evidence + .result-explanation {
    margin-top: 10px;
  }

  /* Keep the badge label on one line so the pill hugs its text. A label that wraps makes the pill
     as wide as the space it was given. The estimate beside it wraps onto two lines instead. */
  .result-top .badge {
    flex: none;
    white-space: nowrap;
  }

  .result-top .confidence {
    min-width: 0;
  }

  /* A little more room around the content of each result card. The sides match the summary card. */
  .result-card {
    padding: 14px 12px;
  }

  /* Whatever ends a card adds no gap of its own, so every card has the same space at the bottom
     as at the top. */
  .result-card > :last-child {
    margin-bottom: 0;
  }

  /* The quoted text from the page on each result card. */
  .snippet {
    font-size: 15px;
  }

  /* The note under the results: smaller text, with a slightly darker divider line above it. */
  .disclaimer {
    padding-top: 12px; /* space between the divider line and the note */
    font-size: 14px;
    border-top-color: rgba(18, 38, 63, 0.16);
  }

  /* Scan error card: a larger title, and room between the message and the Try again button. */
  .error-title {
    font-size: 18px;
  }

  /* Try again is the same size as the Help and Close buttons. */
  .error-card .secondary-button {
    margin-top: 14px;
    min-height: 38px;
    padding: 0 16px;
    font-size: 14px;
  }

  /* Help page: a wider Replay Tutorial button, with more room above it. */
  .help-card .action-button {
    margin-top: 19px; /* merges with the 12px under the result meanings; matches the space below the button */
    padding-left: 32px;
    padding-right: 32px;
    /* Centered in the card. */
    display: block;
    margin-left: auto;
    margin-right: auto;
  }

  /* A little more room at the top and bottom of the Help card. */
  .help-card {
    padding-top: 18px;
    padding-bottom: 18px;
  }

  .tutorial-progress-dots {
    margin-bottom: 14px;
  }

  /* Same width and gap as the Scan text / Scan with images buttons. */
  .tutorial-actions {
    gap: 12px;
    padding: 0 7px;
  }

  .tutorial-progress {
    margin-bottom: 8px;
  }

  .tutorial-copy {
    font-size: 15px;
  }

  .help-list {
    font-size: 15px;
  }

  .consent-card p {
    font-size: 15px;
  }

  /* 20px of space below the Help card (8px margin plus the popup's 12px padding). Short enough
     to fit under the header, so the popup itself never scrolls. */
  .help-card {
    max-height: 414px;
    margin-bottom: 8px;
  }

  /* Same top and bottom padding as the home card. */
  .consent-card {
    padding-top: 18px;
    padding-bottom: 18px;
  }

  .consent-actions {
    gap: 14px;
    margin-top: 18px; /* merges with the 12px under the text, so the gap is 18px */
  }

  /* The image's description from the webpage: the same size and font as the quoted text on text
     cards, a little bolder so it reads as the image's name. */
  /* At most 4 lines: a longer description is cut where the 4th line runs out, with "…". */
  .image-result-name {
    display: -webkit-box;
    -webkit-box-orient: vertical;
    -webkit-line-clamp: 4;
    overflow: hidden;
    font-size: 15px;
    font-weight: 600;
    line-height: 1.4;
  }

  /* Space between a result card's badge and the text or image below it. */
  .result-card .result-top {
    margin-bottom: 12px;
  }

  /* Image result: the thumbnail sits beside the image name, centered on it, with any note
     ("Model score unavailable.") below the name. */
  .image-result-preview {
    display: grid;
    grid-template-columns: 64px minmax(0, 1fr);
    gap: 0 10px;
    align-items: center;
  }

  .image-result-preview > div {
    display: contents;
  }

  .image-result-preview .scan-thumbnail {
    grid-column: 1;
    grid-row: 1;
  }

  .image-result-preview .image-result-name {
    grid-column: 2;
    grid-row: 1;
  }

  .image-result-preview .microcopy {
    grid-column: 2;
    grid-row: 2;
  }
`;
