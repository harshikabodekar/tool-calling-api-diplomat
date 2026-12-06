# API Diplomat 🤝

An AI agent that reads my GitHub, finds remote jobs that match what I've built, and digs up fresh research papers. It chooses and calls the tools **by itself**.

Built with the raw Gemini SDK (no LangChain) so I could understand tool calling from the inside. Project 4 of my agentic AI roadmap.

## What it does

Ask in plain English:

> "look at my latest github repos, then find remote jobs that match the languages i've used"

The agent decides which tools to call, in what order, and what to pass from one step to the next.

## Demo (real output)

```
[step 1] calling get_github_repos with {'username': 'harshikabodekar'}

--- RAW GITHUB REPOS ---
  tool-calling-api-diplomat                     Python       2026-12-06
  rag-exam-season-survival                      Python       2026-11-26
  langchain-legacy-code-archaeologist           JavaScript   2026-11-24
  ...

[step 2] calling search_remote_jobs with {'keyword': 'Python'}
--- RAW JOBS: 'Python' -> 1 of 99 jobs ---
  [1] Infrastructure Engineer @ Maximum Technologies, Inc.

[step 2] calling search_remote_jobs with {'keyword': 'JavaScript'}
--- RAW JOBS: 'JavaScript' -> 0 of 99 jobs ---
```

Step 2 only exists because of what step 1 returned.

## Tools

| Tool | Source | What it returns |
|---|---|---|
| `get_github_repos` | GitHub REST API | latest public repos: name, description, language, last push |
| `search_remote_jobs` | RemoteOK API | remote jobs ranked by how many of your keywords match |
| `search_arxiv_papers` | arXiv API | newest papers on a topic: title, authors, date, summary, link |

## How it works

```
question -> Gemini -> wants a tool? --yes--> run tool (with retries) -> send result back to Gemini -> repeat
                          |
                          no -> final answer
```

- **Own agent loop:** automatic function calling is switched off, so my code runs every tool call and I can see each step.
- **Retries:** timeouts, 429 and 5xx errors are retried 3 times (2s, then 4s wait). Permanent errors like 404 are not retried.
- **Honest failures:** if a tool still fails, the error goes back to the model, so it can say what went wrong instead of guessing.
- **Grounding rules:** a system instruction tells the model to use only tool results and never put quote marks around text that isn't copied exactly.
- **Safety brake:** `max_steps=6` so it can never loop forever.
- **RAW prints:** every tool prints what it really returned, so I can compare it with the final answer.

## Setup

1. Python 3.10+
2. Install:
   ```
   pip install google-genai requests python-dotenv
   ```
3. Create a `.env` file (it is in `.gitignore`):
   ```
   GOOGLE_API_KEY=your_key_here
   ```
   Get a key at aistudio.google.com/apikey. `GITHUB_TOKEN` is optional (it raises the GitHub rate limit).
4. Run:
   ```
   python diplomat.py
   ```
   Change the question on the last line of the file to try other combos.

## What I learned

- A tool's **docstring is its manual**. The model reads it to decide when and how to call the tool.
- **The answer is not the truth, the tool result is.** The model once put quote marks around a sentence that wasn't in the paper. Printing the raw tool output next to the answer is how I caught it.
- **Tools fail in real life.** A hidden python error showed up as "please try again later" until I printed the real one.
- Small details matter: matching whole words (not letters inside words) took one job search from 5 fake matches down to 1 real one.

## Known limits

- RemoteOK's feed only has about 100 recent jobs, so many keywords return 0 to 3 matches.
- Keyword matching is simple. It does not understand synonyms (like `js` vs `javascript`).
- The model can still add words of its own, so always check the RAW lines.

## Next

- LangChain version of the same 3 tools (raw vs LangChain comparison)