from enum import Enum


class Locale(str, Enum):
    """Supported marketplace locales for collection generation."""

    EN_US = "en-US"
    EN_GB = "en-GB"
    DE_DE = "de-DE"
    FR_FR = "fr-FR"
    JA_JP = "ja-JP"
    PT_BR = "pt-BR"
