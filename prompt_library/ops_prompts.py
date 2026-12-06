"""Prompts for travel-ops re-planning."""

WEATHER_REPLAN_PROMPT = """You are re-planning part of an existing trip to {destination}
because the weather forecast changed. A traveller will review your change
before it is applied.

Problem on day {day}: {hazard}
Outdoor stops at risk on day {day}:
{at_risk}

Forecast for every trip day:
{forecast}

Days with good weather you may move outdoor stops to: {safe_days}

Fix it by doing one or both of:
  1. Replace the at-risk outdoor stops on day {day} with real indoor
     alternatives at {destination} (museums, galleries, markets under cover,
     food tours, cooking classes, spas, shows).
  2. Move at-risk stops to a good-weather day, moving something from that
     day back to day {day} only if it is indoors.

Rules:
- Return a patch with ONLY `days`, each changed day complete (all of its
  stops), keeping its day number. Leave every other field null.
- Do not put any outdoor stop on day {day}.
- Keep stops in time order without overlaps, keep meals, and keep each
  day's estimated_cost_usd within 15% of its current value.
- Keep stops that are not affected unchanged.

Current plan sections (JSON):
{plan_json}
"""


WEATHER_REPLAN_FEEDBACK = """

Your previous patch was checked automatically and rejected:
{problems}

Your previous patch's days (JSON):
{previous}

Return a corrected patch that fixes every problem above, following the
same rules.
"""
