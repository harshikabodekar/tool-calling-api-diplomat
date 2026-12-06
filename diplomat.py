import os 
import requests
from dotenv import load_dotenv
from google import genai
from google.genai import types 

load_dotenv()

client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])

def get_github_repos(username:str)->dict:
    """Get a user's latest publich Github repos with name , description, language and last push date."""
    url=f"https://api.github.com/users/{username}/repos?sort=pushed&per_page=10"
    token = os.environ.get("GITHUB_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    res = requests.get(url, headers=headers, timeout=10)
    res.raise_for_status()
    repos=[
        {
            "name":r["name"],
            "description":r["description"],
            "language":r["language"],
            "last_push":r["pushed_at"],
        }
                for r in res.json()
    ]
    print("RAW:", repos)
    return{"repos":repos}

config=types.GenerateContentConfig(tools=[get_github_repos])

response=client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents="what are my latest repos? my username is harshikabodekar",
    config=config 
)
print(response.text)