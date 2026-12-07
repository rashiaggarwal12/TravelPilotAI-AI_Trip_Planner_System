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
    Stop,
    Transportation,
    TravelResponse,
    TripSummary,
    WeatherInfo,
)


def make_travel_response() -> TravelResponse:
    """A plan that passes every verification check (when the regressor
    prediction in the context equals its $600 total). Tests mutate a copy
    of it to trigger one violation at a time.
    """
    return TravelResponse(
        trip_summary=TripSummary(
            destination="Goa, India",
            duration_days=2,
            party_size=2,
            travel_style="Mid-range",
            season="Peak",
            total_budget_usd=600,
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
                theme="Forts and beaches",
                stops=[
                    Stop(start_time="09:00", duration_minutes=120, title="Explore the fort",
                         location="Fort Aguada", category="sightseeing", cost_usd=2),
                    Stop(start_time="11:30", duration_minutes=60, title="Beach shack lunch",
                         location="Candolim Beach", category="meal", cost_usd=20),
                    Stop(start_time="13:00", duration_minutes=180, title="Relax on the beach",
                         location="Baga Beach", category="rest", cost_usd=0),
                    Stop(start_time="17:30", duration_minutes=90, title="Sunset cruise",
                         location="Mandovi River", category="activity", cost_usd=30),
                    Stop(start_time="19:30", duration_minutes=90, title="Seafood dinner",
                         location="Fisherman's Wharf", category="meal", cost_usd=40),
                ],
                estimated_cost_usd=200,
            ),
            DayPlan(
                day=2,
                theme="Old Goa heritage",
                stops=[
                    Stop(start_time="09:30", duration_minutes=150, title="Churches of Old Goa",
                         location="Basilica of Bom Jesus", category="sightseeing", cost_usd=0),
                    Stop(start_time="12:30", duration_minutes=60, title="Goan thali lunch",
                         location="Panjim Market", category="meal", cost_usd=15),
                    Stop(start_time="14:00", duration_minutes=60, title="Parasailing",
                         location="Calangute Beach", category="activity", cost_usd=40),
                ],
                estimated_cost_usd=180,
            ),
        ],
        hotels=[
            Hotel(name="Sea View Resort", price_per_night_usd=90, reason="Beachfront and affordable"),
        ],
        restaurants=[
            Restaurant(name="Fisherman's Wharf", cuisine="Seafood", approx_cost_per_person_usd=20),
        ],
        attractions=[
            Attraction(
                name="Fort Aguada",
                description="17th century Portuguese fort",
                entry_fee_usd=1,
                recommended_time="Morning",
            ),
        ],
        activities=[
            Activity(name="Parasailing", duration_hours=0.5, cost_usd=20, difficulty="Easy"),
        ],
        transportation=Transportation(
            airport_transfer="~$10 by taxi",
            public_transport="Buses available",
            taxi="~$0.20/km",
            metro_bus_train="No metro; buses only",
            rental_vehicle="~$5/day for scooter",
        ),
        budget=BudgetBreakdown(
            accommodation=200,
            food=150,
            transportation=80,
            attractions=70,
            shopping=50,
            miscellaneous=50,
            total_usd=600,
        ),
        currency=CurrencyInfo(
            currency_name="Indian Rupee",
            currency_code="INR",
            usd_to_local_rate=83,
            conversion_example="$100 = ₹8,300",
        ),
        travel_tips=["Carry sunscreen", "Book beach shacks in advance"],
        trip_summary_points=["Relaxing beach getaway", "Best visited in winter"],
    )


@pytest.fixture
def sample_travel_response() -> TravelResponse:
    return make_travel_response()


@pytest.fixture
async def app_with_lifespan(monkeypatch):
    """Runs main.app's lifespan (opens the SQLite checkpointer, compiles
    the graph onto app.state.travel_agent) for tests that hit /query
    directly via ASGITransport, which doesn't trigger lifespan on its own.
    The live exchange-rate lookup is switched off (no network in tests).
    """
    monkeypatch.setattr(main_module, "fx_provider", lambda: None)
    async with main_module.app.router.lifespan_context(main_module.app):
        yield main_module.app


@pytest.fixture(autouse=True)
def _clean_postgres_ops_tables():
    """With DATABASE_URL set (CI's Postgres job), every test starts from
    empty ops tables; tests' tmp-path SQLite monkeypatching covers the
    default backend."""
    from utils import db

    if db.is_postgres():
        from monitoring import store

        store.init_db()
        with store.get_connection() as conn:
            conn.execute("TRUNCATE trips, alerts, proposals, notifications RESTART IDENTITY")
        from observability import tracing

        tracing._init()
        with store.get_connection() as conn:
            conn.execute("TRUNCATE traces RESTART IDENTITY")
    yield
