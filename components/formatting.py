def fmt_money(amount_usd, currency: dict | None = None) -> str:
    """'$600' or '$600 (≈ 49,800 INR)' when an exchange rate is known."""
    if amount_usd is None:
        return "Not available"

    text = f"${amount_usd:,.0f}"

    if currency and currency.get("usd_to_local_rate") and currency.get("currency_code", "USD") != "USD":
        local = amount_usd * currency["usd_to_local_rate"]
        text += f" (≈ {local:,.0f} {currency['currency_code']})"

    return text
