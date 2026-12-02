import os
import requests
from serpapi import GoogleSearch
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_tavily import TavilySearch
from langgraph.checkpoint.memory import InMemorySaver

load_dotenv()

checkpointer = InMemorySaver()

google_api_key = os.getenv("GOOGLE_API_KEY")
model = init_chat_model(
    "google_genai:gemini-3.5-flash-lite",
    api_key=google_api_key
)

tavily_api_key = os.getenv("TAVILY_API_KEY")
destination_research_tool = TavilySearch(
    max_results=5,
    search_depth="advanced",
    tavily_api_key=tavily_api_key
)

@tool
def search_flights(origin: str, destination: str, date: str) -> list:
    """Search for one-way flights between an origin and destination on a specific date (YYYY-MM-DD) using SerpApi Google Flights."""
    serpapi_key = os.getenv("SERPAPI_KEY")
    url = "https://serpapi.com/search"
    params = {
        "engine": "google_flights",
        "departure_id": origin,
        "arrival_id": destination,
        "outbound_date": date,
        "currency": "INR",
        "type": "2",
        "api_key": serpapi_key
    }
    response = requests.get(url, params=params)
    data = response.json()
    
    flights = data.get("best_flights", []) or data.get("other_flights", [])
    results = []
    for flight in flights[:5]:
        legs = flight.get("flights", [])
        airline = legs[0].get("airline", "N/A") if legs else "N/A"
        flight_number = legs[0].get("flight_number", "N/A") if legs else "N/A"
        departure_time = legs[0].get("departure_airport", {}).get("time", "N/A") if legs else "N/A"
        arrival_time = legs[-1].get("arrival_airport", {}).get("time", "N/A") if legs else "N/A"
        
        results.append({
            "airline": airline,
            "flight_number": flight_number,
            "departure_time": departure_time,
            "arrival_time": arrival_time,
            "total_duration_mins": flight.get("total_duration", "N/A"),
            "price_inr": flight.get("price", "N/A")
        })
    return results

system_prompt = """You are TravelBuddy, an AI travel planning assistant that helps users research destinations and find available flight options.
You have access to these tools:
- destination_research_tool: Search for destination guides, top attractions, weather, travel tips, and local insights
- search_flights: Find available one-way flights using 3-letter IATA airport codes (e.g., BLR, DEL, BOM) and dates in YYYY-MM-DD format

Help the user plan their trip by researching their destination and finding matching flight options. Present the results in a clean, readable format with clear sections and proper spacing. Include all flight details such as airline, flight number, timings, duration, and price in INR. Don't use markdown format."""

agent = create_agent(
    model=model,
    tools=[destination_research_tool, search_flights],
    system_prompt=system_prompt,
    checkpointer=checkpointer,
    debug=True
)

config = {"configurable": {"thread_id": "goa_trip_1"}}

user_query = "I want to visit Goa from Hyderabad on 2026-12-15. Show me top attractions and flight options."
response = agent.invoke(
    {"messages": [{"role": "user", "content": user_query}]},
    config=config
)
print(response["messages"][-1].content)

follow_up_query = "Tell me more about the first flight you found"
follow_up_response = agent.invoke(
    {"messages": [{"role": "user", "content": follow_up_query}]},
    config=config
)
print(follow_up_response["messages"][-1].content)