"""English check before text inference (SRS 5.3.3.71), using lingua-language-detector."""

from lingua import Language, LanguageDetectorBuilder

from .config import ENGLISH_MIN_CONFIDENCE

# Common web languages the detector chooses between. Text in other languages is matched to the
# closest of these, which is still "not English" in almost all cases.
LANGUAGES = [
    Language.ENGLISH,
    Language.SPANISH,
    Language.FRENCH,
    Language.GERMAN,
    Language.ITALIAN,
    Language.PORTUGUESE,
    Language.DUTCH,
    Language.RUSSIAN,
    Language.POLISH,
    Language.TURKISH,
    Language.ARABIC,
    Language.HINDI,
    Language.CHINESE,
    Language.JAPANESE,
    Language.KOREAN,
    Language.VIETNAMESE,
    Language.INDONESIAN,
    Language.TAGALOG,
]


class LanguageChecker:
    """Decides whether a text is English, the only language the text model was trained on."""

    def __init__(self):
        """Build the detector. It takes a moment, so the server builds one at startup."""
        self.detector = LanguageDetectorBuilder.from_languages(*LANGUAGES).build()

    def is_english(self, text: str) -> bool:
        """Decide whether a text is English.

        Args:
            text: The normalized text.

        Returns:
            True when English is the most likely language, with at least
            ENGLISH_MIN_CONFIDENCE confidence.
        """
        confidences = self.detector.compute_language_confidence_values(text)
        # No language could be detected at all (e.g. only digits or symbols).
        if not confidences:
            return False
        top = confidences[0]
        return top.language == Language.ENGLISH and top.value >= ENGLISH_MIN_CONFIDENCE
