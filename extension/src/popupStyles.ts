// All of the popup's CSS. Popup.tsx puts it in a <style> tag.

export const popupStyles = `
  :root {
    color-scheme: light;
    font-family: Inter, "Segoe UI", sans-serif;
    background: #f5f7fb;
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
    background: #f5f7fb;
  }

  #root {
    min-height: 420px;
    max-height: 600px;
    overflow-x: hidden;
    overflow-y: auto;
    background: linear-gradient(180deg, #f9fbff 0%, #eef3fa 100%);
  }

  .popup-shell {
    width: 400px;
    min-height: 480px;
    max-height: 520px;
    overflow-x: hidden;
    overflow-y: auto;
    padding: 10px 12px 12px;
    color: #12263f;
    background: linear-gradient(180deg, #f9fbff 0%, #eef3fa 100%);
  }

  .topbar {
    min-height: 52px;
    margin-bottom: 6px;
  }

  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
  }

  .brand-mark {
    width: 28px;
    height: 28px;
    border-radius: 8px;
    display: grid;
    place-items: center;
    background: linear-gradient(135deg, #1d5ef0 0%, #5cd0ff 100%);
    box-shadow: 0 8px 18px rgba(29, 94, 240, 0.25);
  }

  .brand-mark svg {
    width: 16px;
    height: 16px;
    display: block;
  }

  .brand-copy {
    display: flex;
    flex-direction: column;
  }

  .eyebrow {
    display: none;
  }

  .brand-copy h1 {
    margin: 0;
    font-size: 19px;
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
    background: rgba(255, 255, 255, 0.82);
    border: 1px solid rgba(18, 38, 63, 0.08);
    border-radius: 16px;
    box-shadow: 0 10px 26px rgba(15, 33, 52, 0.05);
  }

  .hero-card {
    padding: 10px;
    margin-bottom: 8px;
  }

  .hero-card h2 {
    margin-bottom: 8px;
    font-size: 21px;
  }

  .hero-card p,
  .hero-card .info-banner {
    display: none;
  }

  .mode-list {
    gap: 8px;
    margin-top: 8px;
  }

  .mode-option {
    min-height: 84px;
    height: 84px;
    padding: 8px 10px;
    width: 100%;
    text-align: left;
    border: 1px solid rgba(18, 38, 63, 0.08);
    background: #ffffff;
    border-radius: 12px;
    cursor: pointer;
    color: #17304c;
    transition: border-color 0.15s ease, box-shadow 0.15s ease, transform 0.15s ease;
  }

  .mode-option.selected {
    border-color: rgba(29, 94, 240, 0.35);
    box-shadow: 0 8px 18px rgba(29, 94, 240, 0.1);
    background: linear-gradient(180deg, rgba(29, 94, 240, 0.04), rgba(29, 94, 240, 0.01));
  }

  .mode-option:hover {
    border-color: rgba(29, 94, 240, 0.22);
    transform: translateY(-1px);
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
    border-radius: 12px;
    padding: 12px 14px;
    cursor: pointer;
    transition: transform 0.15s ease, box-shadow 0.15s ease, opacity 0.15s ease;
  }

  .action-button {
    background: linear-gradient(135deg, #0f2f6a 0%, #1d5ef0 100%);
    color: white;
    box-shadow: 0 10px 20px rgba(29, 94, 240, 0.25);
  }

  .secondary-button {
    background: #edf3fb;
    color: #193d63;
    border: 1px solid rgba(18, 38, 63, 0.08);
  }

  .action-button:hover:not(:disabled),
  .secondary-button:hover:not(:disabled) {
    transform: translateY(-1px);
  }

  .action-button:hover:not(:disabled) {
    transform: translateY(-1px);
  }

  .action-button:disabled {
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
    font-size: 13px;
    font-weight: 600;
    color: #1a3553;
  }

  .microcopy {
    margin: 0;
    font-size: 12px;
    line-height: 1.5;
    color: #5d6f84;
  }

  .error-card {
    border-color: rgba(181, 42, 42, 0.12);
    background: rgba(255, 249, 249, 0.9);
    margin-top: 12px;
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

  .summary-dot {
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: #2dbd7a;
    box-shadow: 0 0 0 6px rgba(45, 189, 122, 0.12);
  }

  .summary-dot.warning {
    background: #f3a33a;
    box-shadow: 0 0 0 6px rgba(243, 163, 58, 0.12);
  }

  .summary-title h3 {
    margin: 0;
    font-size: 15px;
    letter-spacing: -0.03em;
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

  .result-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 8px;
  }

  .badge {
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

  .badge.warning {
    background: rgba(243, 163, 58, 0.12);
    border-color: rgba(243, 163, 58, 0.18);
    color: #99621d;
  }

  .badge.inconclusive {
    background: rgba(31, 120, 255, 0.08);
    border-color: rgba(31, 120, 255, 0.14);
    color: #214e9f;
  }

  .badge.unable_to_analyze {
    background: rgba(86, 99, 112, 0.08);
    border-color: rgba(86, 99, 112, 0.14);
    color: #44556a;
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

  .meter.warning > span {
    background: linear-gradient(90deg, #f39d35 0%, #f9c770 100%);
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

  .caveat {
    margin: 6px 0 0;
    text-align: right;
    font-size: 10px;
    font-style: italic;
    color: #5d6f84;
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
    padding: 5px 7px;
    border-radius: 999px;
    font-size: 9px;
    line-height: 1.1;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    background: #edf4ff;
    color: #2f5a9c;
  }

  .tag.warning {
    background: rgba(243, 163, 58, 0.12);
    color: #9a6326;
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

  .pagination {
    display: grid;
    grid-template-columns: auto 1fr auto;
    align-items: center;
    gap: 8px;
    margin-top: 10px;
  }

  .pagination-button {
    border: 1px solid rgba(18, 38, 63, 0.12);
    border-radius: 10px;
    background: #ffffff;
    color: #17304c;
    padding: 8px 10px;
    font-size: 11px;
    font-weight: 700;
    cursor: pointer;
  }

  .pagination-button:disabled {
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

  .help-button {
    min-width: 44px;
    min-height: 44px;
    padding: 0 10px;
    font-size: 14px;
    border: 2px solid #17304c;
    border-radius: 999px;
    background: #ffffff;
    color: #17304c;
    font-weight: 800;
    cursor: pointer;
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
  .caveat, .pagination-count, .help-copy, .help-list, .help-terms {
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
    .popup-shell { padding: 12px; }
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
    padding: 10px 12px 12px;
  }

  #root {
    max-height: 520px;
  }

  .topbar {
    min-height: 52px;
    margin-bottom: 6px;
  }

  .brand-mark {
    width: 28px;
    height: 28px;
    border-radius: 8px;
  }

  .brand-mark svg {
    width: 16px;
    height: 16px;
  }

  .eyebrow {
    display: none;
  }

  .brand-copy h1 {
    font-size: 19px;
  }

  .help-button {
    min-width: 44px;
    min-height: 44px;
    padding: 0 10px;
    font-size: 14px;
  }

  .hero-card {
    padding: 10px;
    margin-bottom: 8px;
  }

  .hero-card h2 {
    margin-bottom: 8px;
    font-size: 21px;
  }

  .hero-card p,
  .hero-card .info-banner {
    display: none;
  }

  .mode-list {
    gap: 8px;
    margin-top: 8px;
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
    margin-bottom: 6px;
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
`;
