import os
import requests
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_tavily import TavilySearch

# Load environment variables from .env file
load_dotenv()

# Step 1: Initialize the Model
google_api_key = os.getenv("GOOGLE_API_KEY")
model = init_chat_model(
    "google_genai:gemini-2.5-flash",
    api_key=google_api_key
)

# Step 2: Create Course Research Tool (Tavily)
tavily_api_key = os.getenv("TAVILY_API_KEY")
course_research_tool = TavilySearch(
    max_results=5,
    search_depth="advanced",
    tavily_api_key=tavily_api_key
)

# Step 3: Create Custom YouTube Search Tool
@tool
def search_courses(skill: str) -> list:
    """Search for free video courses and tutorials on YouTube."""
    youtube_api_key = os.getenv("YOUTUBE_API_KEY")
    url = "https://www.googleapis.com/youtube/v3/search"
    params = {
        "part": "snippet",
        "q": f"{skill} complete course tutorial",
        "type": "video",
        "videoDuration": "long",
        "maxResults": 5,
        "order": "relevance",
        "key": youtube_api_key
    }
    response = requests.get(url, params=params)
    data = response.json()
    items = data.get("items", [])
    results = []
    for item in items:
        video_id = item.get("id", {}).get("videoId", "")
        snippet = item.get("snippet", {})
        results.append({
            "title": snippet.get("title", "N/A"),
            "channel": snippet.get("channelTitle", "N/A"),
            "published_date": snippet.get("publishedAt", "N/A"),
            "description": snippet.get("description", "")[:150],
            "link": f"https://www.youtube.com/watch?v={video_id}" if video_id else "N/A"
        })
    return results

# Step 4: Define System Prompt
system_prompt = """You are a CourseFinder assistant that helps students discover the best learning resources and free video courses for any skill.
You have access to these tools:
- course_research_tool: Research learning roadmaps, free resources, certification paths, and structured guides
- search_courses: Find free video courses and tutorials on YouTube
Help students by:
1. Using course_research_tool to provide a comprehensive learning roadmap
2. Using search_courses to find relevant YouTube tutorials and courses
3. Present results in clear sections: Learning Roadmap and Video Courses
Do NOT use markdown format. Use plain text with clear headings."""

# Step 5: Create and Run the Agent
agent = create_agent(
    model=model,
    tools=[course_research_tool, search_courses],
    system_prompt=system_prompt
)

user_query = "I want to learn Python for Data Science. Give me a learning roadmap and suggest free YouTube courses."
response = agent.invoke({
    "messages": [{"role": "user", "content": user_query}]
})

print(response["messages"][-1].content)