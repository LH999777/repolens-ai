import os
import re
import json
import asyncio
import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
app = FastAPI(title="RepoLens AI")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

PRIORITY_FILES = {
    "readme.md", "package.json", "requirements.txt", "pyproject.toml",
    "dockerfile", "main.py", "app.py", "index.js", "index.ts",
    "server.js", "src/index.js", "src/index.ts", "src/app.tsx", "src/main.py"
}

IGNORE_DIRS = (
    "node_modules/", ".git/", "dist/", "build/", "__pycache__/",
    "venv/", ".venv/", ".next/", "vendor/", "coverage/", "docs/", "tests/"
)

CANDIDATE_MODELS = ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-4-hydrogen"]

class ExplainRequest(BaseModel):
    repo_url: str

class AskRequest(BaseModel):
    repo_context: str
    question: str

def call_gemini_fast(prompt: str, system_instruction: str, json_mode: bool = False):
    last_err = None
    for model_name in CANDIDATE_MODELS:
        try:
            config_kwargs = {
                "system_instruction": system_instruction,
                "temperature": 0.2,
                "response_mime_type": "application/json" if json_mode else "text/plain",
            }
            if "2.5" in model_name:
                config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)

            return client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(**config_kwargs),
            )
        except Exception as e:
            last_err = e
            print(f"[WARN] Model {model_name} failed: {e}")
            continue
    raise last_err

def parse_github_url(url: str):
    match = re.search(r"github\.com/([^/\s]+)/([^/\s#?]+)", url.strip())
    if not match:
        raise ValueError("Invalid GitHub URL. Example: https://github.com/pallets/flask")
    owner, repo = match.group(1), match.group(2).removesuffix(".git")
    return owner, repo

async def fetch_single_file(http: httpx.AsyncClient, owner: str, repo: str, branch: str, path: str):
    raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{path}"
    try:
        r = await http.get(raw_url)
        if r.status_code == 200:
            return path, r.text[:2500]
    except Exception:
        pass
    return path, None

async def fetch_repo_data(owner: str, repo: str):
    headers = {"Accept": "application/vnd.github.v3+json", "User-Agent": "RepoLens-AI"}
    async with httpx.AsyncClient(timeout=10.0, headers=headers) as http:
        print(f"[1/3] Fetching metadata for {owner}/{repo}...")
        repo_res = await http.get(f"https://api.github.com/repos/{owner}/{repo}")
        if repo_res.status_code != 200:
            raise HTTPException(status_code=404, detail=f"GitHub API error ({repo_res.status_code}). Check repo URL or rate limit.")
        meta = repo_res.json()
        branch = meta.get("default_branch", "main")

        tree_res = await http.get(f"https://api.github.com/repos/{owner}/{repo}/git/trees/{branch}?recursive=1")
        if tree_res.status_code != 200:
            raise HTTPException(status_code=400, detail="Could not fetch repository file tree.")

        tree_items = tree_res.json().get("tree", [])
        file_paths = [
            item["path"] for item in tree_items
            if item["type"] == "blob" and not item["path"].lower().startswith(IGNORE_DIRS)
        ]

        selected = []
        for p in file_paths:
            if p.lower() in PRIORITY_FILES or p.lower() == "readme.md":
                selected.append(p)
        for p in file_paths:
            if len(selected) >= 6:
                break
            if p not in selected and p.count("/") <= 2 and p.endswith((".py", ".js", ".ts", ".tsx", ".go", ".rs", ".java", ".cpp", ".html")):
                selected.append(p)

        print(f"[2/3] Downloading {len(selected[:6])} key files in parallel...")
        tasks = [fetch_single_file(http, owner, repo, branch, p) for p in selected[:6]]
        results = await asyncio.gather(*tasks)
        file_contents = {path: text for path, text in results if text}

        return {
            "full_name": meta.get("full_name"),
            "description": meta.get("description") or "No description provided",
            "stars": meta.get("stargazers_count", 0),
            "language": meta.get("language") or "Multiple",
            "tree": file_paths[:60],
            "files": file_contents
        }

@app.get("/")
def serve_ui():
    return FileResponse("index.html")

@app.post("/api/explain")
async def explain_repo(req: ExplainRequest):
    try:
        owner, repo = parse_github_url(req.repo_url)
        data = await fetch_repo_data(owner, repo)

        prompt = f"""Analyze this GitHub repository and return a concise structured architectural guide.
Repository: {data['full_name']} ({data['stars']} stars, Language: {data['language']})
Description: {data['description']}

Folder Structure:
{chr(10).join(data['tree'])}

Key File Contents:
{json.dumps(data['files'], indent=2)}

Return STRICT JSON matching this schema:
{{
  "project_name": "string",
  "one_liner": "clear 1-sentence summary",
  "architecture_summary": "2-3 sentence summary of module interactions",
  "tech_stack": [{{"name": "string", "category": "Language|Framework|Database|Tooling", "role": "short role"}}],
  "mermaid_diagram": "valid Mermaid.js graph TD string using double quotes around labels like A[\\"Client\\"] --> B[\\"API\\"]",
  "key_files": [{{"path": "string", "purpose": "what this file does", "complexity": "Low|Medium|High"}}],
  "execution_flow": ["Step 1", "Step 2", "Step 3"],
  "setup_commands": ["git clone ...", "pip install ..."],
  "onboarding_tips": ["Tip 1", "Tip 2", "Tip 3"]
}}"""

        print("[3/3] Synthesizing architecture with Gemini...")
        response = await asyncio.to_thread(
            call_gemini_fast,
            prompt,
            "You are a principal software architect. Output ONLY valid JSON.",
            True,
        )
        print("[DONE] Architecture generated successfully!")
        result_json = json.loads(response.text)
        result_json["meta"] = {
            "full_name": data["full_name"],
            "stars": data["stars"],
            "language": data["language"],
            "file_count": len(data["tree"]),
            "tree_preview": data["tree"][:40]
        }
        return {"status": "success", "data": result_json}
    except Exception as e:
        print(f"[ERROR] {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/ask")
async def ask_codebase(req: AskRequest):
    try:
        response = await asyncio.to_thread(
            call_gemini_fast,
            f"Repository Context:\n{req.repo_context}\n\nQuestion: {req.question}",
            "Answer concisely using clean bullet points and file paths.",
            False,
        )
        return {"status": "success", "answer": response.text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))