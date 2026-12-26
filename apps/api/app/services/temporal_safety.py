from __future__ import annotations

import re
import unicodedata


NEGATION_PATTERNS = (
    r"\b(?:nahi|nahin|nhi|nai|naheen)\b",
    r"\b(?:mat|never|not)\b",
    r"\b(?:isn|wasn|weren|hasn|haven|hadn)['’]t\b",
    r"नहीं",
    r"मत\s",
)


UNCERTAINTY_PATTERNS = (
    r"\b(?:shayad|shayed|shaayad|sayad)\b",
    r"\b(?:agar|yadi|kaash)\b",
    r"\b(?:perhaps|probably|possibly|maybe)\b",
    r"\b(?:might|could|would|should)\b",
    r"\b(?:suppose|assuming|hypothetically)\b",
    r"शायद",
    r"संभवतः",
    r"अगर",
    r"यदि",
    r"\b(?:mumkin|sambhav|ho sakta hai|"
    r"ho sakti hai|ho sakte hain)\b",

    r"\b(?:soch rahe hain|soch raha hai|"
    r"soch rahi hai)\b",
)


COMMAND_PATTERNS = (
    r"^(?:please\s+)?(?:cancel|complete|finish|"
    r"reopen|restart|resume|reschedule|"
    r"postpone|replace|withdraw|call off)\b",

    r"\b(?:you must|you should|you need to|"
    r"make sure to|remember to)\b",

    r"\b(?:kar do|kar dena|karna hai|"
    r"karna hoga|karo|kar dijiye)\b",

    r"कर दो",
    r"कर देना",
    r"करना है",
    r"करना होगा",
    r"कर दीजिए",
    r"\b(?:karni hai|karne hain|karna padega|"
    r"karni hogi|karne honge)\b",

    r"\b(?:kar sakte hain|kar sakta hai|"
    r"kar sakti hai)\b",
)


QUOTATION_PATTERNS = (
    r"\b(?:example sentence|sample sentence|"
    r"example statement|sample statement)\b",

    r"\b(?:hypothetical example|for example|"
    r"for instance|as an example)\b",

    r"\b(?:the phrase|the sentence|the quote)\b",

    r"\b(?:imagine|pretend)\b",

    r"उदाहरण",
    r"मान लीजिए",
)


PARTIAL_SCOPE_PATTERNS = (
    r"\b(?:preparation|preparations|planning|"
    r"setup|draft|prototype|subtask|"
    r"prerequisite|prerequisites)\b",

    r"\b(?:partially|partly|almost|"
    r"nearly|halfway)\b",

    r"\b(?:first|initial|preliminary)\s+"
    r"(?:phase|stage|step|review|test)\b",

    r"\b(?:taiyari|tayari|aadha|adha)\b",

    r"तैयारी",
    r"आंशिक",
    r"लगभग",
)


def _normalize(text: str | None) -> str:
    return unicodedata.normalize(
        "NFKC",
        text or "",
    ).casefold().strip()


def _matches(
    text: str,
    patterns: tuple[str, ...],
) -> bool:
    return any(
        re.search(pattern, text)
        for pattern in patterns
    )


def source_safety_reasons(
    text: str,
) -> list[str]:

    normalized = _normalize(text)

    if not normalized:
        return ["SEMANTIC_EMPTY_SOURCE"]

    reasons = []

    if _matches(
        normalized,
        NEGATION_PATTERNS,
    ):
        reasons.append("SEMANTIC_NEGATION")

    if _matches(
        normalized,
        UNCERTAINTY_PATTERNS,
    ):
        reasons.append("SEMANTIC_UNCERTAINTY")

    if _matches(
        normalized,
        COMMAND_PATTERNS,
    ):
        reasons.append("SEMANTIC_COMMAND")

    if _matches(
        normalized,
        QUOTATION_PATTERNS,
    ):
        reasons.append("SEMANTIC_QUOTATION")

    return reasons


def relationship_safety_reasons(
    source_text: str,
    target_text: str,
) -> list[str]:

    reasons = source_safety_reasons(
        source_text,
    )

    source = _normalize(source_text)
    target = _normalize(target_text)

    for pattern in PARTIAL_SCOPE_PATTERNS:
        if (
            re.search(pattern, source)
            and not re.search(pattern, target)
        ):
            reasons.append(
                "SEMANTIC_PARTIAL_SCOPE"
            )
            break

    return reasons