// The RealEye logo mark: an eye inside the four corner brackets of a viewfinder, drawn in lines.
// It uses the current text color, so each place that shows it can color it.

// The eye: an almond outline drawn as a line, and a small solid pupil.
const EYE_OUTLINE_PATH = "M5.5 12C7.2 9 9.4 7.6 12 7.6s4.8 1.4 6.5 4.4c-1.7 3-3.9 4.4-6.5 4.4S7.2 15 5.5 12Z";
const PUPIL_PATH = "M14 12a2 2 0 1 1-4 0a2 2 0 1 1 4 0Z";

// The four corner brackets of the viewfinder around the eye.
const CORNERS_PATH =
  "M4 8V5.5A1.5 1.5 0 0 1 5.5 4H8M16 4h2.5A1.5 1.5 0 0 1 20 5.5V8" +
  "M20 16v2.5a1.5 1.5 0 0 1-1.5 1.5H16M8 20H5.5A1.5 1.5 0 0 1 4 18.5V16";

/**
 * Render the logo mark.
 *
 * @param props.size Width and height in pixels. Leave it out to size the mark with CSS.
 * @returns The SVG element.
 */
export default function RealEyeMark({ size }: { size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
    >
      <path d={CORNERS_PATH} stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
      <path d={EYE_OUTLINE_PATH} stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
      <path d={PUPIL_PATH} fill="currentColor" />
    </svg>
  );
}
