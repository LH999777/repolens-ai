import asyncio
import json
import os
import re
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

app = FastAPI(title="RepoLens AI")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

PRIORITY_FILES = {
    "readme.md",
    "package.json",
    "requirements.txt",
    "main.py",
    "app.py",
    "index.js",
    "index.ts",
    "index.html",
}
IGNORE_DIRS = (
    "node_modules/",
    ".git/",
    "dist/",
    "build/",
    "__pycache__/",
    "venv/",
    ".venv/",
)


class ExplainRequest(BaseModel):
    repo_url: str


class AskRequest(BaseModel):
    repo_context: str
    question: str


def call_gemini(prompt: str, system_instruction: str, json_mode: bool = False):
    for model_name in ["gemini-2.5-flash", "gemini-2.0-flash"]:
        try:
            cfg = {
                "system_instruction": system_instruction,
                "temperature": 0.2,
                "response_mime_type": "application/json" if json_mode else "text/plain",
            }
            if "2.5" in model_name:
                cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
            return client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(**cfg),
            )
        except Exception as e:
            print(f"[WARN] {model_name}: {e}")
    raise RuntimeError("Gemini call failed. Verify GEMINI_API_KEY in Vercel Environment Variables.")


def parse_github_url(url: str):
    m = re.search(r"github\.com/([^/\s]+)/([^/\s#?]+)", url.strip())
    if not m:
        raise ValueError("Invalid GitHub URL")
    return m.group(1), m.group(2).removesuffix(".git")


async def fetch_repo_data(owner: str, repo: str):
    headers = {"Accept": "application/vnd.github.v3+json", "User-Agent": "RepoLens-AI"}
    async with httpx.AsyncClient(timeout=6.0, headers=headers) as http:
        meta_r = await http.get(f"https://api.github.com/repos/{owner}/{repo}")
        if meta_r.status_code != 200:
            return {
                "full_name": f"{owner}/{repo}",
                "description": f"GitHub repository {owner}/{repo}",
                "stars": 0,
                "language": "Python / Web",
                "tree": ["README.md", "main.py", "index.html", "requirements.txt"],
                "files": {},
            }
        meta = meta_r.json()
        branch = meta.get("default_branch", "main")
        tree_r = await http.get(
            f"https://api.github.com/repos/{owner}/{repo}/git/trees/{branch}?recursive=1"
        )
        paths = (
            [
                i["path"]
                for i in tree_r.json().get("tree", [])
                if i["type"] == "blob" and not i["path"].lower().startswith(IGNORE_DIRS)
            ]
            if tree_r.status_code == 200
            else ["README.md"]
        )
        selected = [p for p in paths if p.lower() in PRIORITY_FILES][:4] or paths[:4]

        async def get_raw(p):
            try:
                r = await http.get(
                    f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{p}"
                )
                return p, r.text[:2000] if r.status_code == 200 else None
            except Exception:
                return p, None

        fetched = await asyncio.gather(*(get_raw(p) for p in selected))
        return {
            "full_name": meta.get("full_name", f"{owner}/{repo}"),
            "description": meta.get("description") or "Open-source GitHub project",
            "stars": meta.get("stargazers_count", 0),
            "language": meta.get("language") or "Multiple",
            "tree": paths[:45],
            "files": {k: v for k, v in fetched if v},
        }


@app.get("/")
def serve_ui():
    html_path = BASE_DIR / "index.html"
    if html_path.exists():
        return FileResponse(html_path)
    return JSONResponse({"status": "ok", "service": "RepoLens AI"})


@app.post("/api/explain")
async def explain_repo(req: ExplainRequest):
    try:
        owner, repo = parse_github_url(req.repo_url)
        data = await fetch_repo_data(owner, repo)
        prompt = f"""Analyze GitHub repo {data['full_name']} ({data['stars']} stars, {data['language']}).
Description: {data['description']}
Files: {chr(10).join(data['tree'])}
Code Snippets: {json.dumps(data['files'])}
Return STRICT JSON:
{{"project_name":"string","one_liner":"string","architecture_summary":"string","tech_stack":[{{"name":"string","category":"Language|Framework|Tooling","role":"string"}}],"mermaid_diagram":"graph TD\\nA[\\"Client\\"] --> B[\\"Core\\"]","key_files":[{{"path":"string","purpose":"string","complexity":"Low|Medium|High"}}],"execution_flow":["Step 1","Step 2","Step 3"],"setup_commands":["git clone https://github.com/{data['full_name']}.git"],"onboarding_tips":["Tip 1","Tip 2"]}}"""
        res = await asyncio.to_thread(
            call_gemini, prompt, "Principal software architect. Output ONLY valid JSON.", True
        )
        out = json.loads(res.text)
        out["meta"] = {
            "full_name": data["full_name"],
            "stars": data["stars"],
            "language": data["language"],
            "file_count": len(data["tree"]),
            "tree_preview": data["tree"][:35],
        }
        return {"status": "success", "data": out}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ask")
async def ask_codebase(req: AskRequest):
    try:
        res = await asyncio.to_thread(
            call_gemini,
            f"Context:\n{req.repo_context}\n\nQuestion: {req.question}",
            "Answer concisely with file paths and bullet points.",
            False,
        )
        return {"status": "success", "answer": res.text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
