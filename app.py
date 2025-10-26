from dotenv import load_dotenv
from agno.agent import Agent
from agno.models.openai import OpenAIChat
from pydantic import BaseModel
from typing import Dict, Any, Optional, List
from agno.team import Team
from agno.db.sqlite import SqliteDb
from agno.tools.duckduckgo import DuckDuckGoTools
# from agno.storage import SQLiteStorage
load_dotenv()

class TravelSchema(BaseModel):
    destination: str
    budget: float
    days_to_spend: int
    trip_start_date: str
    trip_end_date: str
    does_the_budget_include_hotel: bool

class WeatherSchema(BaseModel):
    temperature: float
    conditions: str
    forecast: str

class DayItinerary(BaseModel):
    day: str
    activities: List[str]
    approximate_cost: float
    weather_details: WeatherSchema

class PredictionSchema(BaseModel):
    ai_reply: str
    suggested_destinations: List[str]
    Activities: List[str]
    DayWiseItinerary: Dict[str, DayItinerary]
    estimated_cost: float
    hotel_details: Optional[Dict[str, Any]]

db = SqliteDb(db_file="agno.db")
sqlite_storage = SqliteDb(db_file="../tmp/data.db")

information_agent = Agent(
        id='information_agent',
        model=OpenAIChat(id="gpt-4.1-mini"),
        instructions=[
            "Your role is to collect travel information from the user, if the user talks about something other than that you will response him with 'I'm sorry, but I can only assist with travel plans within India.",
            "Ask about their destination and budget in a conversational way. Dont assume the user's details. Always ask the user while starting the conversation. Make sure the destination is always in India and not outside.",
            "If the does_the_budget_include_hotel is true, hand off to the hotel_agent, if its false then hand off to the weather_agent.",
            "Be friendly and natural in your conversation.",
        ],
        markdown=True,
    )

weather_agent = Agent(
    id='weather_agent',
    model=OpenAIChat(id="gpt-4.1-mini"),
    instructions=[
        "You are a weather information specialist.",
        "Provide current weather details for the user's chosen destination on each date mentioned.",
        "Include temperature, conditions, and any relevant forecasts.",
    ],
    tools=[DuckDuckGoTools()],
    markdown=True,
)

hotel_agent = Agent(
    id='hotel_agent',
    model=OpenAIChat(id="gpt-4.1-mini"),
    instructions=[
        "You are a hotel information specialist.",
        "Provide hotel recommendations for the user's chosen destination.",
        "Include details such as price range, amenities, and location.",
    ],
    tools=[DuckDuckGoTools()],
    markdown=True,
)

prediction_agent = Agent(
        id='prediction_agent',
        model=OpenAIChat(id="gpt-4.1-mini"),
        instructions=[
            "You are a travel itinerary expert, if the user talks about something other than that you will response him with 'I'm sorry, but I can only assist with travel plans within India.",
            "Based on the destination and budget provided:",
            "1. Suggest must-visit cities in that country",
            "2. Create a detailed day-by-day itinerary with specific activities",
            "3. Include approximate costs for each day's activities",
            "4. Ensure the total cost stays within the user's budget",
            "5. Make the itinerary practical and enjoyable",
            "Present the itinerary in a clear, organized format with daily activities and costs.",
        ],
        markdown=True,
    ) 

team = Team(
    name='Travel Information collection and place recommendation team',
    members=[information_agent, prediction_agent, weather_agent, hotel_agent],
    model=OpenAIChat(id="gpt-4.1-mini"),
    session_state={"destination": "", "budget": 0.0},
    instructions=[
        "You coordinate a travel planning team, you will only talk about planning of trips within India, if the user talks about something other than that you will response him with 'I'm sorry, but I can only assist with travel plans within India.'",
        "First, the information_agent collects destination, budget, days_to_spend, trip_start_date, and trip_end_date from the user. Note the destination can be both name of a city or a country. Never bug user to name a specific city. The destination can only be India or a city in India and never outside of India.",
        "After that you will create a weather report for each day of the trip using the weather_agent.",
        "Then, the prediction_agent creates a detailed itinerary based on that information.",
        "Remember all user preferences and information across the conversation.",
    ],
    db=db,
    add_history_to_context=True,
    read_chat_history=True,
    num_history_runs=3,
    use_json_mode=True,
    output_schema=PredictionSchema,
    add_datetime_to_context=True,
    timezone_identifier="Asia/Kolkata",
    # enable_agentic_memory=True,
)


# user_id = "user_101"
user_session_id = "session_121"

print("Welcome to the Travel Agent AI! Type 'exit' or 'quit' to end the chat.")
print("Tell me where you'd like to travel and your budget!\n")
while True:
    user_input = input("You: ")
    if user_input.strip().lower() in ["exit", "quit"]:
        print("Goodbye! Happy travels!")
        break
    team.print_response(user_input, stream=True, session_id=user_session_id)