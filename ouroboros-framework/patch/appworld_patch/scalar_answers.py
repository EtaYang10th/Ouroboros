"""Conservative formatting of submitted scalar answers, shared with offline replay."""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any


_AMOUNT = re.compile(r"\$\s*(-?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?)")
_DURATION = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s+(hour|minute|day|month|year)s?", re.I)


def normalize_scalar(instruction: str, submitted: Any) -> Any:
    """Keep ambiguous strings, explicit formatting instructions and non-scalars intact."""
    if not isinstance(submitted, str) or not instruction:
        return submitted
    if re.search(r"\b(?:include the (?:currency|dollar)|with (?:a |the )?(?:currency|dollar) "
                 r"symbol|format(?:ted)? as|including units)\b", instruction, re.I):
        return submitted
    money = _AMOUNT.fullmatch(submitted.strip())
    duration = _DURATION.fullmatch(submitted.strip())
    if money and re.search(
        r"\b(?:how much|amount|cost|price|dollars?|total|paid|spent|balance|sum)\b",
        instruction, re.I,
    ):
        digits = money.group(1).replace(",", "")
    elif duration and re.search(
        rf"\b(?:how many|in)\s+{duration.group(2)}s?\b", instruction, re.I,
    ):
        digits = duration.group(1)
    else:
        return submitted
    # Do not round a value or change the units. Require a lossless JSON number.
    if len(digits) > 32:
        return submitted
    exact = Decimal(digits)
    number = int(exact) if exact == int(exact) else float(exact)
    return number if Decimal(str(number)) == exact else submitted
