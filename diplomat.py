import os
import re
import requests
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])


def get_github_repos(username: str) -> dict:
    """Get a user's latest public GitHub repos with name, description, language and last push date."""
    url = f"https://api.github.com/users/{username}/repos?sort=pushed&per_page=10"
    token = os.environ.get("GITHUB_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    res = requests.get(url, headers=headers,  timeout=10,)
    res.raise_for_status()
    repos = [
        {
            "name": r["name"],
            "description": r["description"],
            "language": r["language"],
            "last_push": r["pushed_at"],
        }
        for r in res.json()
    ]
    print("RAW:", repos)
    return {"repos": repos}


def search_remote_jobs(keyword: str) -> dict:
    """Search remote tech jobs. Pass 1 to 3 simple words like 'python ai' or 'react'. Returns title, company, tags, link and date."""
    res = requests.get(
        "https://remoteok.com/api",
        headers={"User-Agent": "api-diplomat-learning-project"},
        timeout=10,
    )
    res.raise_for_status()
    jobs = res.json()[1:]
    words = keyword.lower().split()
    scored = []
    for j in jobs:
        text = str(j.get("position")) + " " + " ".join(j.get("tags") or [])
        found = set(re.findall(r"[a-z0-9+#]+", text.lower()))
        score = sum(1 for w in words if w in found)
        if score > 0:
            scored.append(
                (
                    score,
                    {
                        "title": j.get("position"),
                        "company": j.get("company"),
                        "tags": j.get("tags"),
                        "link": j.get("url"),
                        "date": j.get("date"),
                        "words_matched": score,
                    },
                )
            )
    scored.sort(key=lambda x: x[0], reverse=True)
    matches = [item for score, item in scored]
    print("RAW JOBS:", repr(keyword), "->", len(matches), "matches out of", len(jobs), "jobs")
    return {"jobs": matches[:5]}


MODEL = "gemini-3.5-flash-lite"

TOOLS = {
    "get_github_repos": get_github_repos,
    "search_remote_jobs": search_remote_jobs,
}

config = types.GenerateContentConfig(
    tools=[get_github_repos, search_remote_jobs],
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)


def call_tool_with_retry(name, args, max_tries=3):
    for attempt in range(1, max_tries + 1):
        try:
            return TOOLS[name](**args)
        except requests.exceptions.RequestException as e:
            status = getattr(e.response, "status_code", None)
            permanent = status is not None and status < 500 and status != 429
            print(f"[retry] {name} failed (try {attempt}/{max_tries}): {e}")
            if permanent or attempt == max_tries:
                return {"error": f"{name} failed: {e}"}
            time.sleep(2 ** attempt)


def run_agent(question, max_steps=6):
    contents = [types.Content(role="user", parts=[types.Part(text=question)])]
    for step in range(1, max_steps + 1):
        response = client.models.generate_content(
            model=MODEL, contents=contents, config=config
        )
        calls = response.function_calls
        if not calls:
            return response.text
        contents.append(response.candidates[0].content)
        result_parts = []
        for call in calls:
            args = dict(call.args)
            print(f"[step {step}] calling {call.name} with {args}")
            result = call_tool_with_retry(call.name, args)
            result_parts.append(
                types.Part.from_function_response(name=call.name, response=result)
            )
        contents.append(types.Content(role="user", parts=result_parts))
    return "stopped: too many steps"


print(run_agent("find me 5 remote python ai jobs"))