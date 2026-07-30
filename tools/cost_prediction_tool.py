from typing import List, Literal

from langchain.tools import tool

from exception.exceptionhandling import ModelNotTrainedError
from logger.logging import get_logger
from ml.data.destination_catalog import SEASONS, TRAVEL_STYLES
from ml.predict import get_cost_predictor

logger = get_logger(__name__)


class CostPredictionTool:
    def __init__(self):
        self.cost_prediction_tool_list = self._setup_tools()

    def _setup_tools(self) -> List:

        @tool
        def predict_trip_cost(
            destination: str,
            season: Literal[*SEASONS],
            travel_style: Literal[*TRAVEL_STYLES],
            duration_days: int,
            party_size: int,
        ) -> str:
            """Predict the total trip cost in USD using the trained cost regressor.

            ALWAYS call this to get the Estimated Total Budget for the trip
            overview and the Total row of the budget breakdown. Never compute
            the total budget yourself by summing hotel/food/activity costs.
            """
            try:
                predictor = get_cost_predictor()
            except ModelNotTrainedError as e:
                logger.error("Cost regressor unavailable: %s", e.message)
                return "Cost prediction model is temporarily unavailable; estimate the total conservatively and note it is unverified."

            result = predictor.predict(
                destination=destination,
                season=season,
                travel_style=travel_style,
                duration_days=duration_days,
                party_size=party_size,
            )

            caveat = (
                ""
                if result["destination_recognized"]
                else " (this destination wasn't in the model's training catalog, so the estimate relies mainly on season/style/duration/party size)"
            )

            return (
                f"Predicted total trip cost for {destination}: "
                f"${result['predicted_total_cost_usd']:,.2f} USD{caveat}. "
                f"Model held-out error: MAE ${predictor.metrics['mae_usd']:,.2f}, "
                f"RMSE ${predictor.metrics['rmse_usd']:,.2f}."
            )

        return [predict_trip_cost]
