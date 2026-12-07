"""Fill in a plan's currency block when the LLM left it out.

The schema keeps `currency` optional and the budget specialist only
converts when the traveller mentions a currency, so 14 of 18 eval plans
had none. Monitoring needs the planned USD->local rate as its baseline,
so instead of hoping the model includes it, code derives the currency
from the destination's country and takes today's rate, which is the
right baseline: the plan's USD prices were estimated today.
"""

from typing import Optional, Tuple

from exception.exceptionhandling import TravelPlannerError
from logger.logging import get_logger
from models.travel_response import CurrencyInfo, TravelResponse

logger = get_logger(__name__)

COUNTRY_CURRENCIES = {
    # Destination catalog
    "india": ("INR", "Indian Rupee"),
    "thailand": ("THB", "Thai Baht"),
    "indonesia": ("IDR", "Indonesian Rupiah"),
    "malaysia": ("MYR", "Malaysian Ringgit"),
    "vietnam": ("VND", "Vietnamese Dong"),
    "morocco": ("MAD", "Moroccan Dirham"),
    "egypt": ("EGP", "Egyptian Pound"),
    "turkey": ("TRY", "Turkish Lira"),
    "peru": ("PEN", "Peruvian Sol"),
    "brazil": ("BRL", "Brazilian Real"),
    "south africa": ("ZAR", "South African Rand"),
    "czech republic": ("CZK", "Czech Koruna"),
    "japan": ("JPY", "Japanese Yen"),
    "south korea": ("KRW", "South Korean Won"),
    "united kingdom": ("GBP", "British Pound"),
    "united states": ("USD", "US Dollar"),
    "united arab emirates": ("AED", "UAE Dirham"),
    "australia": ("AUD", "Australian Dollar"),
    "switzerland": ("CHF", "Swiss Franc"),
    "iceland": ("ISK", "Icelandic Krona"),
    "new zealand": ("NZD", "New Zealand Dollar"),
    "singapore": ("SGD", "Singapore Dollar"),
    # Eurozone
    **{c: ("EUR", "Euro") for c in (
        "portugal", "spain", "italy", "austria", "netherlands", "greece", "france", "germany", "ireland",
        "belgium", "croatia", "finland", "malta", "slovenia", "slovakia", "estonia", "latvia", "lithuania",
        "luxembourg", "cyprus",
    )},
    # Other common destinations
    "canada": ("CAD", "Canadian Dollar"),
    "mexico": ("MXN", "Mexican Peso"),
    "china": ("CNY", "Chinese Yuan"),
    "hong kong": ("HKD", "Hong Kong Dollar"),
    "taiwan": ("TWD", "New Taiwan Dollar"),
    "philippines": ("PHP", "Philippine Peso"),
    "cambodia": ("KHR", "Cambodian Riel"),
    "sri lanka": ("LKR", "Sri Lankan Rupee"),
    "nepal": ("NPR", "Nepalese Rupee"),
    "maldives": ("MVR", "Maldivian Rufiyaa"),
    "argentina": ("ARS", "Argentine Peso"),
    "chile": ("CLP", "Chilean Peso"),
    "colombia": ("COP", "Colombian Peso"),
    "kenya": ("KES", "Kenyan Shilling"),
    "tanzania": ("TZS", "Tanzanian Shilling"),
    "jordan": ("JOD", "Jordanian Dinar"),
    "qatar": ("QAR", "Qatari Riyal"),
    "saudi arabia": ("SAR", "Saudi Riyal"),
    "israel": ("ILS", "Israeli Shekel"),
    "hungary": ("HUF", "Hungarian Forint"),
    "poland": ("PLN", "Polish Zloty"),
    "denmark": ("DKK", "Danish Krone"),
    "norway": ("NOK", "Norwegian Krone"),
    "sweden": ("SEK", "Swedish Krona"),
}

_COUNTRY_ALIASES = {
    "usa": "united states", "us": "united states", "united states of america": "united states",
    "uk": "united kingdom", "england": "united kingdom", "scotland": "united kingdom",
    "uae": "united arab emirates", "czechia": "czech republic", "türkiye": "turkey", "turkiye": "turkey",
    "korea": "south korea", "holland": "netherlands",
}


def currency_for_destination(destination: str) -> Optional[Tuple[str, str]]:
    """"Goa, India" -> ("INR", "Indian Rupee"). A destination with no
    country part ("Singapore") is looked up as a country itself."""
    country = destination.rsplit(",", 1)[-1].strip().lower()
    country = _COUNTRY_ALIASES.get(country, country)
    return COUNTRY_CURRENCIES.get(country)


def backfill_currency(plan: TravelResponse, fx) -> TravelResponse:
    """Returns the plan with a complete currency block priced at today's
    live rate where one can be derived. The LLM's own rate is a guess (often
    stale), so a live quote always replaces it; the LLM's rate is kept only
    when the rate service is down. Never raises: a plan without currency is
    still a valid plan.

    `fx` is a monitoring.signals FxProvider (anything with quote(code)).
    """
    current = plan.currency
    code, name = (current.currency_code.upper(), current.currency_name) if current else (None, None)
    if not code:
        found = currency_for_destination(plan.trip_summary.destination)
        if found is None:
            logger.info("No currency known for %s; leaving plan without one.", plan.trip_summary.destination)
            return plan
        code, name = found

    if code == "USD":
        rate = 1.0
    else:
        try:
            quote = fx.quote(code) if fx is not None else None
        except TravelPlannerError as e:
            logger.warning("Could not fetch %s rate for currency backfill: %s", code, e)
            quote = None
        if quote is None:
            return plan
        rate = quote.usd_to_local_rate

    if current is not None and current.usd_to_local_rate == rate and current.currency_code.upper() == code:
        return plan
    if current is not None and current.usd_to_local_rate:
        logger.info("Replacing the plan's %s rate %.4g with the live rate %.4g.", code, current.usd_to_local_rate, rate)

    plan = plan.model_copy(deep=True)
    plan.currency = CurrencyInfo(
        currency_name=name,
        currency_code=code,
        usd_to_local_rate=rate,
        conversion_example=f"1 USD ≈ {rate:,.2f} {code}",
    )
    return plan
