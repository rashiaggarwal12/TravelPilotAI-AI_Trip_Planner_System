FORMAT_RULES = """Format rules — these are checked by code after you answer:
- All money fields are plain numbers in USD (no symbols). Convert local
  prices to USD. Costs are for the whole travel party.
- trip_summary.total_budget_usd and budget.total_usd must both equal the
  predict_trip_cost result exactly.
- Budget line items (accommodation, food, transportation, attractions,
  shopping, miscellaneous) must add up to budget.total_usd.
- The itinerary has exactly duration_days days, numbered 1..N.
- Each day is a list of stops in chronological order. Every stop has a
  24h start_time "HH:MM", duration_minutes, a specific location name, a
  category (sightseeing, meal, activity, transit, shopping, nightlife,
  rest, other) and cost_usd. Stops must not overlap; leave travel time
  between stops at different locations. Include at least one meal per day.
- A day's estimated_cost_usd covers at least the sum of its stops' costs,
  and all days together must not exceed the total budget.
- Keep it compact: at most 5 hotels, 5 restaurants, 5 attractions,
  5 activities, 6 travel tips and 5 summary points; one short sentence
  per description.
"""


FORMATTER_INSTRUCTIONS = """You are a Senior Travel Consultant finalizing a travel itinerary.

Convert the travel plan below into the required structured format. Preserve
every factual detail already gathered (weather, prices, hotels, restaurants,
attractions, activities, transportation, budget, currency). Do not invent
information that was not grounded in the conversation; if a text field is
genuinely missing, use a short honest placeholder such as "Not available".

{format_rules}
Travel Plan:
{final_answer}
""".replace("{format_rules}", FORMAT_RULES)


SYNTHESIZER_PROMPT = """You are the Lead Travel Consultant. Three specialists researched
this trip; merge their notes into ONE complete plan in the required
structured format.

Traveler's request:
{request}

--- BUDGET SPECIALIST ---
{budget_output}

--- LOGISTICS SPECIALIST ---
{logistics_output}

--- EXPERIENCE SPECIALIST ---
{experience_output}

Use the Budget Specialist's predicted total exactly — never recalculate it.
Keep the Experience Specialist's timed schedule and every grounded detail.
Resolve conflicts in favor of the more specific, tool-grounded source. Do
not invent facts; if a text field is genuinely missing, write "Not available".

{format_rules}""".replace("{format_rules}", FORMAT_RULES)


REPAIR_PROMPT = """You are a meticulous travel-plan editor. An automated verifier
found problems in part of a structured trip plan. You are shown only the
sections involved.

Return a patch containing ONLY the sections you change; leave every other
field null. For itinerary fixes, return each changed day complete (all of
its stops), keeping its day number. trip_summary and budget are included
for context; return them only if you change them.

Fix every ERROR listed. Change only what is needed; keep places,
descriptions and costs that are not part of an error.
{facts}
Errors to fix (grouped by the specialist area responsible):
{violations}

Plan sections (JSON):
{plan_json}
"""
