import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.processing import StableDiffusionProcessing

from lib_negpip import IS_NEO, IS_REFORGE

NEG_PATTERN = re.compile(r"\(\s*(?:[^\\(:)]|\\[\(\)])+?\s*\:\s*-\s*\d*\.?\d+\s*\)")


def reset_prompt_cache(p: "StableDiffusionProcessing"):
    if hasattr(p, "clear_prompt_cache"):
        p.clear_prompt_cache()

    c = 3 if (IS_NEO or IS_REFORGE) else 2
    for name in ("cached_c", "cached_uc", "cached_hr_c", "cached_hr_uc"):
        cache = getattr(p, name, None)
        if isinstance(cache, list):
            for i in range(len(cache)):
                cache[i] = None
        elif name in ("cached_c", "cached_uc"):
            setattr(p, name, [None] * c)


def hr_dealer(p: "StableDiffusionProcessing") -> tuple[bool, bool]:
    return (
        bool(getattr(p, "hr_prompts", None)),
        bool(getattr(p, "hr_negative_prompts", None)),
    )


def has_negative(prompt: str) -> bool:
    return bool(re.search(NEG_PATTERN, prompt))


def have_negative(prompts: list[str]) -> bool:
    return any(has_negative(p) for p in prompts)


def any_negative(p: "StableDiffusionProcessing") -> bool:
    return any(
        [
            have_negative(getattr(p, "prompts", None) or ()),
            have_negative(getattr(p, "negative_prompts", None) or ()),
            have_negative(getattr(p, "hr_prompts", None) or ()),
            have_negative(getattr(p, "hr_negative_prompts", None) or ()),
        ]
    )
