# RepoLens AI — GitHub Project Architecture Explainer

Instant codebase onboarding, dependency mapping, and interactive AI walkthroughs powered by the **Google Gemini API** (Structured JSON Output + Live Codebase Q&A).

## Features
- **Automated Architecture Synthesis:** Extracts repository tree and key source files to generate tech stack cards, execution flow, quickstart commands, and file-level complexity analysis.
- **Interactive System Diagram:** Renders live Mermaid.js architecture and data-flow diagrams.
- **Ask the Codebase:** Multi-turn Q&A grounded in the analyzed repository context.
- **1-Click Documentation Export:** Downloads a ready-to-commit `ARCHITECTURE.md` file.

## Quickstart
```bash
pip install fastapi uvicorn google-genai python-dotenv pydantic httpx
# Add GEMINI_API_KEY=your_key to a local .env file
uvicorn main:app --reload --port 8000
