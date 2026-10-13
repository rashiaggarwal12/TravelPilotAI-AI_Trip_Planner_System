"""Maps our destination catalog (ml/data/destination_catalog.py) to their
Wikivoyage article titles, for ingestion only (rag/ingest.py). Not needed
at query time — retrieval keys off the slugified destination name.
"""

DESTINATION_TO_WIKIVOYAGE_TITLE = {
    "Goa, India": "Goa",
    "Bangkok, Thailand": "Bangkok",
    "Bali, Indonesia": "Bali",
    "Kuala Lumpur, Malaysia": "Kuala Lumpur",
    "Hanoi, Vietnam": "Hanoi",
    "Marrakech, Morocco": "Marrakesh",
    "Cairo, Egypt": "Cairo",
    "Istanbul, Turkey": "Istanbul",
    "Cusco, Peru": "Cusco",
    "Rio de Janeiro, Brazil": "Rio de Janeiro",
    "Cape Town, South Africa": "Cape Town",
    "Lisbon, Portugal": "Lisbon",
    "Prague, Czech Republic": "Prague",
    "Kyoto, Japan": "Kyoto",
    "Seoul, South Korea": "Seoul",
    "Barcelona, Spain": "Barcelona",
    "Rome, Italy": "Rome",
    "Vienna, Austria": "Vienna",
    "Amsterdam, Netherlands": "Amsterdam",
    "Santorini, Greece": "Santorini",
    "Paris, France": "Paris",
    "London, United Kingdom": "London",
    "New York City, USA": "New York City",
    "Dubai, UAE": "Dubai",
    "Sydney, Australia": "Sydney",
    "Zurich, Switzerland": "Zurich",
    "Reykjavik, Iceland": "Reykjavik",
    "Queenstown, New Zealand": "Queenstown (New Zealand)",
    "Singapore": "Singapore",
}
