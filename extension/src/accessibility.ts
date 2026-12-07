// Text shown in the popup: the scan mode buttons and the Help view.

/** Title and description of the two scan mode buttons. */
export const POPUP_MODE_COPY = {
  screen: {
    title: "Screen Scan",
    description: "Check visible text and optionally images.",
  },
  selected: {
    title: "Selected Content",
    description: "Check only the content you select.",
  },
} as const;

/** The numbered steps in the Help view. */
export const HELP_STEPS = [
  "Open a webpage you want to check.",
  "Click the RealEye extension icon.",
  "Choose Screen Scan or Selected Content.",
  "Choose Scan text or Scan with images. Image analysis asks for permission each time.",
  "Review the results and any warnings.",
  "Select Open Explanation for more details.",
  "Dismiss warnings or close the results when finished.",
] as const;

/** What each result label means, shown in the Help view. */
export const RESULT_MEANINGS = {
  possibleAi: "A check found a possible sign of AI generation.",
  strongAi: "The text model found stronger signs of AI generation. Results can be wrong.",
  noAi: "The completed checks found no warning signs. AI-generated content can still receive this result.",
  unavailable: "RealEye could not complete a check or assess this item.",
  skipped: "Text outside the 200–5,000 character range is skipped.",
} as const;
