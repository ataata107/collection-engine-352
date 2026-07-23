import json
import re
from abc import ABC, abstractmethod

from collection_engine.enums.locale import Locale

_LOCALE_LINE_PATTERN = re.compile(r"for locale (?P<locale>[\w-]+)\.")
_EVIDENCE_LINE_PATTERN = re.compile(r"^- (?P<title>.+?): ", re.MULTILINE)

_LOCALE_PHRASING: dict[Locale, dict[str, str]] = {
    Locale.EN_US: {"prefix": "Collection", "verb": "Featuring"},
    Locale.EN_GB: {"prefix": "Collection", "verb": "Featuring"},
    Locale.DE_DE: {"prefix": "Kollektion", "verb": "Mit"},
    Locale.FR_FR: {"prefix": "Collection", "verb": "Avec"},
    Locale.JA_JP: {"prefix": "コレクション", "verb": "内容:"},
    Locale.PT_BR: {"prefix": "Coleção", "verb": "Com"},
}


class CollectionGenerator(ABC):
    """Abstraction over an LLM text-completion call, so the generation layer
    is swappable between a deterministic local stand-in (used here) and a
    hosted LLM API."""

    @abstractmethod
    def complete(self, prompt: str) -> str:
        """Return raw generated text (expected to be a JSON object with
        `title` and `description` fields) for `prompt`."""


class TemplateCollectionGenerator(CollectionGenerator):
    """Deterministic, offline stand-in for an LLM completion endpoint.

    Parses the locale and product evidence embedded in the prompt (as
    produced by `build_collection_prompt`) and renders a locale-flavored
    JSON response, so the generation pipeline can be developed and tested
    without network access or API credentials.
    """

    def complete(self, prompt: str) -> str:
        locale_match = _LOCALE_LINE_PATTERN.search(prompt)
        try:
            locale = Locale(locale_match.group("locale")) if locale_match else Locale.EN_US
        except ValueError:
            locale = Locale.EN_US
        phrasing = _LOCALE_PHRASING[locale]

        titles = _EVIDENCE_LINE_PATTERN.findall(prompt)
        title = f"{phrasing['prefix']}: {' & '.join(titles[:2])}" if titles else phrasing["prefix"]
        description = f"{phrasing['verb']} {', '.join(titles)}." if titles else ""

        return json.dumps({"title": title, "description": description})
