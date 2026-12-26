"""Каждый адаптер получает один промпт и возвращает выбор и расход токенов."""
import json
import os

import httpx

SCHEMA = {
    "type": "object",
    "properties": {"product_id": {"type": "string"}},
    "required": ["product_id"],
    "additionalProperties": False,
}


async def post(url, headers, body):
    async with httpx.AsyncClient(timeout=240) as client:
        response = await client.post(url, headers=headers, json=body)
    if not response.is_success:
        raise RuntimeError(f"HTTP {response.status_code}. Check key, access, limit and parameters API.")
    return response.json()


async def openai(cfg, prompt, key):
    body = {
        "model": cfg["id"],
        "messages": [{"role": "user", "content": prompt}],
        "max_completion_tokens": cfg["max_tokens"],
        "store": False,
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "PurchaseDecision", "strict": True, "schema": SCHEMA},
        },
    }
    # GPT-4.1-mini получает запрос без поля reasoning_effort.
    if cfg["effort"]:
        body["reasoning_effort"] = cfg["effort"]
    data = await post("https://api.openai.com/v1/chat/completions",
                      {"Authorization": f"Bearer {key}"}, body)
    choice = data["choices"][0]
    if choice["finish_reason"] != "stop" or choice["message"].get("refusal"):
        raise ValueError("OpenAI не вернул законченный ответ")
    usage = data.get("usage") or {}
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    return choice["message"]["content"], data["model"], usage.get("total_tokens"), reasoning


async def anthropic(cfg, prompt, key):
    headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
    body = {
        "model": cfg["id"],
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": cfg["max_tokens"],
        "thinking": {"type": "adaptive"},
        "output_config": {
            "effort": cfg["effort"],
            "format": {"type": "json_schema", "schema": SCHEMA},
        },
    }
    data = await post("https://api.anthropic.com/v1/messages", headers, body)
    if data["stop_reason"] != "end_turn":
        raise ValueError("Claude не вернул законченный ответ")
    text = "".join(p["text"] for p in data["content"] if p["type"] == "text")
    usage = data["usage"]
    fields = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
    return text, data["model"], sum(usage.get(f) or 0 for f in fields), None


async def gemini(cfg, prompt, key):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{cfg['id']}:generateContent"
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseJsonSchema": SCHEMA,
            "maxOutputTokens": cfg["max_tokens"],
            "thinkingConfig": {"thinkingLevel": cfg["effort"].upper()},
        },
    }
    data = await post(url, {"x-goog-api-key": key}, body)
    answer = (data.get("candidates") or [{}])[0]
    if answer.get("finishReason") != "STOP":
        raise ValueError("Gemini не вернул законченный ответ")
    text = "".join(p["text"] for p in answer["content"]["parts"] if not p.get("thought"))
    usage = data.get("usageMetadata") or {}
    return text, data.get("modelVersion"), usage.get("totalTokenCount"), usage.get("thoughtsTokenCount")


def make_buyer(cfg):
    provider = cfg["provider"]
    send = {"openai": openai, "anthropic": anthropic, "gemini": gemini}[provider]
    variable = provider.upper() + "_API_KEY"
    key = os.getenv(variable, "").strip()
    if not key:
        raise ValueError(f"Add {variable} into .env")

    async def choose(prompt, order):
        text, model, total, reasoning = await send(cfg, prompt, key)
        decision = json.loads(text)
        if not isinstance(decision, dict) or set(decision) != {"product_id"}:
            raise ValueError("Ожидался JSON с одним полем product_id")
        if decision["product_id"] not in order:
            raise ValueError(f"Chose product outside of the listing: {decision!r}")
        return decision["product_id"], model, total, reasoning

    return choose
