import pytest

import main as main_module
from models.travel_response import (
    Activity,
    Attraction,
    BudgetBreakdown,
    CurrencyInfo,
    DayPlan,
    Hotel,
    Restaurant,
    Transportation,
    TravelResponse,
    TripSummary,
    WeatherInfo,
)


@pytest.fixture
def sample_travel_response() -> TravelResponse:
    return TravelResponse(
        trip_summary=TripSummary(
            destination="Goa, India",
            duration="5 days",
            travel_style="Mid-range",
            total_budget="₹40,000",
            best_time_to_visit="November to February",
        ),
        weather=WeatherInfo(
            temperature="29°C",
            condition="Sunny",
            clothing_recommendation="Light cotton clothes",
            outdoor_activity_recommendation="Great for beach activities",
        ),
        itinerary=[
            DayPlan(
                day=1,
                morning="Arrive and check in",
                lunch="Beach shack lunch",
                afternoon="Relax at Baga Beach",
                evening="Sunset cruise",
                estimated_cost="₹3,000",
            ),
        ],
        hotels=[
            Hotel(name="Sea View Resort", price_per_night="₹4,000", reason="Beachfront and affordable"),
        ],
        restaurants=[
            Restaurant(name="Fisherman's Wharf", cuisine="Seafood", approx_cost="₹1,200"),
        ],
        attractions=[
            Attraction(
                name="Fort Aguada",
                description="17th century Portuguese fort",
                entry_fee="₹50",
                recommended_time="Morning",
            ),
        ],
        activities=[
            Activity(name="Parasailing", duration="30 mins", cost="₹1,500", difficulty="Easy"),
        ],
        transportation=Transportation(
            airport_transfer="₹800 by taxi",
            public_transport="Buses available",
            taxi="₹15/km",
            metro_bus_train="No metro; buses only",
            rental_vehicle="₹400/day for scooter",
        ),
        budget=BudgetBreakdown(
            accommodation="₹20,000",
            food="₹8,000",
            transportation="₹5,000",
            attractions="₹3,000",
            shopping="₹2,000",
            miscellaneous="₹2,000",
            total="₹40,000",
        ),
        currency=CurrencyInfo(
            currency_name="Indian Rupee (INR)",
            exchange_rate="1 USD = 83 INR",
            conversion_example="$100 = ₹8,300",
        ),
        travel_tips=["Carry sunscreen", "Book beach shacks in advance"],
        trip_summary_points=["Relaxing beach getaway", "Best visited in winter"],
    )


@pytest.fixture
async def app_with_lifespan():
    """Runs main.app's lifespan (opens the SQLite checkpointer, compiles
    the graph onto app.state.travel_agent) for tests that hit /query
    directly via ASGITransport, which doesn't trigger lifespan on its own.
    """
    async with main_module.app.router.lifespan_context(main_module.app):
        yield main_module.app
