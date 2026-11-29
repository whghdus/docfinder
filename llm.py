"""LLM 호출. 제공자, 모델, 키는 .env에서 읽는다."""
import json, os, urllib.request
from functools import lru_cache
from dotenv import load_dotenv

load_dotenv()


@lru_cache
def gemini_client(key):
    # 요청마다 새로 만들면 연결이 끊기는 문제가 있어서 재사용한다
    from google import genai
    return genai.Client(api_key=key)


def ask(prompt: str) -> str:
    provider, model = os.environ["LLM_PROVIDER"], os.environ["LLM_MODEL"]
    key = os.getenv("LLM_API_KEY")
    if provider == "ollama":
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "stream": False}
        req = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=600))["message"]["content"]
    if provider == "anthropic":
        import anthropic
        r = anthropic.Anthropic(api_key=key).messages.create(
            model=model, max_tokens=2000, messages=[{"role": "user", "content": prompt}])
        return r.content[0].text
    if provider == "openai":
        from openai import OpenAI
        r = OpenAI(api_key=key).chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}])
        return r.choices[0].message.content
    if provider == "gemini":
        r = gemini_client(key).models.generate_content(model=model, contents=prompt)
        return r.text
    raise ValueError(f"지원하지 않는 LLM_PROVIDER: {provider}")
