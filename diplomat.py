import os
import re
import time
import requests
import xml.etree.ElementTree as ET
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
    res = requests.get(url, headers=headers, timeout=10)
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
    print("\n--- RAW GITHUB REPOS ---")
    for r in repos:
        print(f"  {r['name']:<45} {str(r['language']):<12} {r['last_push'][:10]}")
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
    print(f"\n--- RAW JOBS: {keyword!r} -> {len(matches)} of {len(jobs)} jobs ---")
    for m in matches[:5]:
        print(f"  [{m['words_matched']}] {m['title']} @ {m['company']}")
    return {"jobs": matches[:5]}


def search_arxiv_papers(topic: str) -> dict:
    """Search the latest arXiv research papers about a topic like 'agentic ai' or 'tool calling'. Returns title, authors, date, summary and link."""
    res = requests.get(
        "https://export.arxiv.org/api/query",
        params={
            "search_query": f'all:"{topic}"',
            "start": 0,
            "max_results": 5,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        },
        timeout=15,
    )
    res.raise_for_status()
    ns = {"a": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(res.text)
    papers = []
    for entry in root.findall("a:entry", ns):
        papers.append(
            {
                "title": " ".join(entry.find("a:title", ns).text.split()),
                "authors": [au.find("a:name", ns).text for au in entry.findall("a:author", ns)][:3],
                "published": entry.find("a:published", ns).text[:10],
                "summary": " ".join(entry.find("a:summary", ns).text.split())[:500] + "...",
                "link": entry.find("a:id", ns).text,
            }
        )
    print(f"\n--- RAW PAPERS: {topic!r} -> {len(papers)} papers ---")
    for p in papers:
        print(f"  {p['published']}  {p['title'][:70]}")
    return {"papers": papers}


MODEL = "gemini-3.5-flash-lite"

TOOLS = {
    "get_github_repos": get_github_repos,
    "search_remote_jobs": search_remote_jobs,
    "search_arxiv_papers": search_arxiv_papers,
}

config = types.GenerateContentConfig(
    system_instruction="Use only facts from tool results. Never put quote marks around text unless it is copied exactly from a tool result. If a tool fails, say so and do not suggest other sources.When asked to match jobs to my repos: first call get_github_repos, then call search_remote_jobs with single-word keywords taken from the repo languages, and say which keyword gave which jobs.If the same job appears under several keywords, list it once and mention all the matching keywords.",
    tools=[get_github_repos, search_remote_jobs, search_arxiv_papers],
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
            print(f"\n[step {step}] calling {call.name} with {args}")
            result = call_tool_with_retry(call.name, args)
            result_parts.append(
                types.Part.from_function_response(name=call.name, response=result)
            )
        contents.append(types.Content(role="user", parts=result_parts))
    return "stopped: too many steps"


print(run_agent("look at my latest github repos (username harshikabodekar), then find remote jobs that match the languages i've used"))