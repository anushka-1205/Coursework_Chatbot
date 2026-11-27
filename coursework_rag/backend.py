import base64
import json
import mimetypes
import os
from pathlib import Path
from threading import Lock
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class ModelError(RuntimeError):
    """A model could not complete the requested structured task."""


def parse_structured(output: str) -> dict:
    output = output.strip()
    if output.startswith("```"):
        output = output.split("\n", 1)[1].rsplit("```", 1)[0]
    try:
        parsed = json.loads(output)
    except json.JSONDecodeError:
        start, end = output.find("{"), output.rfind("}")
        if start < 0 or end < start:
            raise ModelError("The model returned no JSON object") from None
        parsed = json.loads(output[start:end + 1])
    if isinstance(parsed, str) and parsed.lstrip().startswith(("{", "[")):
        parsed = json.loads(parsed)
    if isinstance(parsed, dict):
        return parsed
    if isinstance(parsed, list) and parsed:
        if all(isinstance(item, dict) and "part" in item for item in parsed):
            return {"parts": parsed}
        if all(type(item) is bool for item in parsed):
            return {"points": parsed}
        if len(parsed) == 1 and isinstance(parsed[0], dict):
            return parsed[0]
    raise ModelError("The model returned an unsupported JSON shape")


class ChatBackend:
    """Configurable OpenAI-compatible chat interface, including local providers."""

    def __init__(self, url: str, model: str, key: str, *, vision: bool = False, timeout: float = 45,
                 json_mode: bool = True):
        self.url = url.rstrip("/")
        self.model = model
        self.key = key
        self.vision = vision
        self.timeout = timeout
        self.json_mode = json_mode
        self._usage_lock = Lock()
        self._usage = {"requests": 0, "responses_with_usage": 0, "prompt_tokens": 0, "completion_tokens": 0}

    def usage(self) -> dict:
        with self._usage_lock:
            return dict(self._usage)

    @classmethod
    def configured(cls, prefix: str = "COURSEWORK_MODEL") -> "ChatBackend | None":
        if not (url := os.getenv(f"{prefix}_URL")):
            return None
        if prefix == "COURSEWORK_MODEL":
            model = os.getenv(prefix)
        else:
            model = os.getenv(f"{prefix}_MODEL")
        if not model:
            raise ValueError(f"Configure the model name for {prefix}_URL")
        return cls(url, model, os.getenv(f"{prefix}_KEY", ""), vision=os.getenv(f"{prefix}_VISION") == "1",
                   json_mode=os.getenv(f"{prefix}_JSON", "1") == "1")

    def complete(self, system: str, payload: dict, *, images: tuple[Path, ...] = ()) -> dict:
        text = json.dumps(payload, ensure_ascii=False)
        content = text
        if self.vision and images:
            content = [{"type": "text", "text": text}]
            for path in images:
                media_type = mimetypes.guess_type(path.name)[0] or ""
                if media_type not in {"image/png", "image/jpeg", "image/webp"} or path.stat().st_size > 5_000_000:
                    continue
                raw = base64.b64encode(path.read_bytes()).decode("ascii")
                content.append({"type": "image_url", "image_url": {"url": f"data:{media_type};base64,{raw}"}})
        body = {
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
        }
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        try:
            with self._usage_lock:
                self._usage["requests"] += 1
            request = Request(f"{self.url}/chat/completions", data=json.dumps(body).encode(), headers=headers)
            with urlopen(request, timeout=self.timeout) as response:
                result = json.load(response)
            usage = result.get("usage") or {}
            counts = [usage.get(key) for key in ("prompt_tokens", "completion_tokens")] if isinstance(usage, dict) else []
            if counts and all(type(value) is int and value >= 0 for value in counts):
                with self._usage_lock:
                    self._usage["responses_with_usage"] += 1
                    self._usage["prompt_tokens"] += counts[0]
                    self._usage["completion_tokens"] += counts[1]
            choice = result["choices"][0]
            output = choice["message"]["content"]
            if isinstance(output, list):
                output = "".join(item.get("text", "") for item in output if isinstance(item, dict))
            if not isinstance(output, str) or not output.strip():
                raise ModelError("The model returned no answer text")
            return parse_structured(output)
        except HTTPError as error:
            raise ModelError(f"Model returned HTTP {error.code}") from error
        except TimeoutError as error:
            raise ModelError("Model response timed out") from error
        except URLError as error:
            raise ModelError(f"Model connection failed ({type(error.reason).__name__})") from error
        except OSError as error:
            raise ModelError(f"Model connection failed ({type(error).__name__})") from error
        except ValueError as error:
            raise ModelError("The model returned malformed structured JSON") from error
        except (KeyError, TypeError, IndexError, AttributeError) as error:
            raise ModelError("The model response omitted expected fields") from error
