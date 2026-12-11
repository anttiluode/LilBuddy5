"""Read-only, bounded observations from fixed sources."""
import datetime
import json
from urllib.request import Request, urlopen
from urllib.error import HTTPError

MODEL = "gemma3:1b"
LOCAL = "http://127.0.0.1:11434/api/"
HN = "https://hacker-news.firebaseio.com/v0/"


def clean(value, limit=320):
    return " ".join(str(value).replace("⟦", "(").replace("⟧", ")").split())[:limit]


def request(url, data=None, timeout=12):
    payload = None if data is None else json.dumps(data).encode()
    req = Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=timeout) as response:
        body = response.read(500001)
    if len(body) > 500000:
        raise ValueError("response too large")
    return json.loads(body)


def peer(question, report=lambda message: None):
    data = {"model": MODEL, "stream": False, "options": {"num_predict": 55, "num_ctx": 1024},
            "messages": [{"role": "system", "content": "Answer briefly in one or two sentences."},
                         {"role": "user", "content": clean(question)}]}
    report(f"Contacting Ollama · {MODEL} (model load and reply may take a moment)")
    try:
        answer = request(LOCAL + "chat", data, 90)
    except HTTPError as exc:
        if exc.code != 404:
            raise
        report(f"Downloading {MODEL} through Ollama")
        request(LOCAL + "pull", {"model": MODEL, "stream": False}, 300)
        report(f"Download finished · loading {MODEL} and waiting for its reply")
        answer = request(LOCAL + "chat", data, 90)
    return clean(answer["message"]["content"])


def headline():
    for item in request(HN + "topstories.json")[:5]:
        story = request(HN + f"item/{int(item)}.json")
        if story and story.get("type") == "story" and story.get("title"):
            return f'{clean(story["title"], 180)} (Hacker News item {int(item)})'
    raise ValueError("no headline available")


def clock():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")
