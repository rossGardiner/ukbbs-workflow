import re
from pathlib import Path


def available_haduk_years(had_dir, variables):
    """Find annual UK 1 km files, excluding regional and 30-year averages."""
    files = {v: set() for v in variables}
    for path in Path(had_dir).rglob("*.nc"):
        for v in variables:
            match = re.fullmatch(
                rf"{re.escape(v)}_hadukgrid_uk_1km_ann_(?P<year>\d{{4}})01-(?P=year)12\.nc",
                path.name,
                flags=re.IGNORECASE,
            )
            if match:
                files[v].add(int(match.group(1)))
    return files


def choose_training_window(bird_first, cutoff, context, history, file_years):
    """Return a common training start and exact annual extraction interval."""
    common = set.intersection(*(set(ys) for ys in file_years.values()))
    if cutoff not in common:
        missing = [v for v, ys in file_years.items() if cutoff not in ys]
        raise FileNotFoundError(
            f"HadUK files missing at forecast origin {cutoff}: {missing}. "
            "Cannot form the evaluation climate window."
        )
    climate_first = cutoff
    while climate_first - 1 in common:
        climate_first -= 1
    first_original_origin = bird_first + context - 1
    first_origin = max(first_original_origin, climate_first + history - 1)
    if first_origin >= cutoff:
        raise ValueError(
            f"No eligible training origins: first={first_origin}, cutoff={cutoff}. "
            "Download more earlier HadUK years or shorten HISTORY_YEARS / CONTEXT_YEARS."
        )
    return dict(
        first_original_origin=first_original_origin,
        first_origin=first_origin,
        first_bird_context_year=first_origin - context + 1,
        climate_first_available=climate_first,
        climate_start=first_origin - history + 1,
        climate_end=cutoff,
    )
