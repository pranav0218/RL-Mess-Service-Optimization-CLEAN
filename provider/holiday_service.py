import requests
from django.core.cache import cache
from datetime import date

NAGER_URL = "https://date.nager.at/api/v3/PublicHolidays/{year}/IN"

def get_indian_holidays(year=None):
    """Fetch Indian public holidays for given year (cached for 24 hours)."""
    if year is None:
        year = date.today().year

    cache_key = f"indian_holidays_{year}"
    holidays = cache.get(cache_key)

    if holidays is not None:
        return holidays  # return cached

    try:
        url = NAGER_URL.format(year=year)
        response = requests.get(url, timeout=5)
        response.raise_for_status()
        holidays_data = response.json()

        # Convert to set for fast lookup
        holiday_dates = {h["date"] for h in holidays_data}

        # Cache for 1 day (86400 seconds)
        cache.set(cache_key, holiday_dates, timeout=86400)
        return holiday_dates

    except Exception as e:
        print("Holiday API error:", e)
        return set()  # return empty set on failure


def is_indian_public_holiday(check_date):
    """Check if a specific date is a public holiday in India."""
    year = check_date.year
    holidays = get_indian_holidays(year)
    return check_date.isoformat() in holidays
