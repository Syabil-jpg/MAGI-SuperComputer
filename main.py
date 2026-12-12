import os
import re
import json
import asyncio
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from google import genai
from google.genai import types
from openai import AsyncOpenAI

load_dotenv()
app = FastAPI()

# Initialize AI Clients (100% Free Tier Setup: Gemini + Groq)
gemini_client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
groq_client = AsyncOpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

class QueryRequest(BaseModel):
    prompt: str

BASE_RULES = """
You are a supercomputer node in the MAGI system. Analyze the user's dilemma from your assigned persona.
You MUST respond ONLY in valid JSON with this exact structure:
{"vote": "APPROVE" or "DENY", "reasoning": "2-3 concise sentences explaining your decision."}
Never abstain. Pick APPROVE or DENY.
"""

PERSONAS = {
    "MELCHIOR": BASE_RULES + "Persona: MELCHIOR-1 (The Scientist). Focus strictly on logic, data, efficiency, and objective feasibility.",
    "BALTHASAR": BASE_RULES + "Persona: BALTHASAR-2 (The Mother). Focus strictly on safety, ethics, risk mitigation, and protecting people from harm.",
    "CASPER": BASE_RULES + "Persona: CASPER-3 (The Woman). Focus strictly on human emotion, intuition, creativity, and personal fulfillment."
}

def extract_json(raw_text: str) -> dict:
    """Safely extracts the JSON object even if a reasoning model includes extra text."""
    match = re.search(r"\{.*\}", raw_text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON object found in model output: {raw_text[:100]}")
    return json.loads(match.group(0))

async def ask_melchior(prompt: str):
    model_id = "openai/gpt-oss-20b"
    try:
        res = await groq_client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": PERSONAS["MELCHIOR"]},
                {"role": "user", "content": prompt}
            ]
        )
        data = extract_json(res.choices[0].message.content)
        data["model"] = "GPT-OSS-20B"
        return data
    except Exception as e:
        return {"vote": "ERROR", "reasoning": str(e), "model": "GPT-OSS-20B"}

async def ask_balthasar(prompt: str):
    model_id = "gemini-3.5-flash-lite"
    try:
        res = await gemini_client.aio.models.generate_content(
            model=model_id,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=PERSONAS["BALTHASAR"],
                response_mime_type="application/json"
            )
        )
        data = json.loads(res.text)
        data["model"] = "GEMINI-3.5"
        return data
    except Exception as e:
        return {"vote": "ERROR", "reasoning": str(e), "model": "GEMINI-3.5"}

async def ask_casper(prompt: str):
    try:
        models_page = await groq_client.models.list()
        available = [
            m.id for m in models_page.data
            if m.id != "openai/gpt-oss-20b"
            and "whisper" not in m.id
            and "guard" not in m.id
            and "tts" not in m.id
            and "orpheus" not in m.id
        ]
        chosen_model = "openai/gpt-oss-120b" if "openai/gpt-oss-120b" in available else available[0]
        short_name = chosen_model.split("/")[-1].upper()

        res = await groq_client.chat.completions.create(
            model=chosen_model,
            messages=[
                {"role": "system", "content": PERSONAS["CASPER"]},
                {"role": "user", "content": prompt}
            ]
        )
        data = extract_json(res.choices[0].message.content)
        data["model"] = short_name
        return data
    except Exception as e:
        return {"vote": "ERROR", "reasoning": str(e), "model": "GROQ"}

@app.get("/")
async def serve_ui():
    return FileResponse("index.html")

@app.post("/deliberate")
async def deliberate(req: QueryRequest):
    melchior, balthasar, casper = await asyncio.gather(
        ask_melchior(req.prompt),
        ask_balthasar(req.prompt),
        ask_casper(req.prompt)
    )
    return {
        "MELCHIOR": melchior,
        "BALTHASAR": balthasar,
        "CASPER": casper
    }