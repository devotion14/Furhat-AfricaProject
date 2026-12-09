"""Cloud model clients: chat (MiniMax, Groq as backup) and speech-to-text (Groq Whisper).

Both providers speak the OpenAI-compatible HTTP API, so one small client covers
them; switching provider or model is a change in config/live.json, not code.

API keys are NEVER stored in the repository. They are read from environment
variables (MINIMAX_API_KEY, GROQ_API_KEY) or from config/keys.json, which is
git-ignored (copy config/keys.example.json).

Every call has a hard timeout and returns None on any failure; the caller
decides the fallback. Nothing here raises into the live loop.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import time
import wave

import numpy as np
import requests

from .config import CONFIG_DIR

log = logging.getLogger("nuru.llm")

KEYS_FILE = CONFIG_DIR / "keys.json"


def load_key(name: str) -> str | None:
    """name = 'minimax' or 'groq'. Environment variable wins over keys.json."""
    env = os.environ.get(f"{name.upper()}_API_KEY")
    if env:
        return env.strip()
    try:
        return (json.loads(KEYS_FILE.read_text()).get(f"{name}_api_key") or "").strip() or None
    except (FileNotFoundError, ValueError):
        return None


class ChatClient:
    """OpenAI-compatible /chat/completions client."""

    def __init__(self, name: str, base_url: str, model: str, key: str | None,
                 timeout_s: float = 8.0, json_mode: bool = False, max_tokens: int = 300,
                 extra: dict | None = None):
        self.extra = extra or {}              # provider-specific body fields, e.g. MiniMax thinking off
        self.name, self.base_url, self.model, self.key = name, base_url.rstrip("/"), model, key
        self.timeout_s, self.json_mode, self.max_tokens = timeout_s, json_mode, max_tokens
        self.last_latency_s = None
        self.last_error = None

    @property
    def available(self) -> bool:
        return bool(self.key)

    def chat(self, messages: list[dict], temperature: float = 0.7, timeout_s: float | None = None) -> str | None:
        if not self.key:
            self.last_error = "no API key"
            return None
        body = {"model": self.model, "messages": messages, "temperature": temperature,
                "max_tokens": self.max_tokens}
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        body.update(self.extra)
        t0 = time.time()
        try:
            r = requests.post(f"{self.base_url}/chat/completions", json=body, timeout=timeout_s or self.timeout_s,
                              headers={"Authorization": f"Bearer {self.key}"})
            self.last_latency_s = time.time() - t0
            if r.status_code != 200:
                self.last_error = f"HTTP {r.status_code}: {r.text[:200]}"
                log.warning("%s chat failed: %s", self.name, self.last_error)
                return None
            text = r.json()["choices"][0]["message"]["content"] or ""
            return strip_reasoning(text)
        except (requests.RequestException, KeyError, IndexError, ValueError) as e:
            self.last_latency_s = time.time() - t0
            self.last_error = str(e)
            log.warning("%s chat failed: %s", self.name, e)
            return None


def strip_reasoning(text: str) -> str:
    """Reasoning models (e.g. MiniMax-M2) may prefix <think>...</think>; drop it."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def extract_json(text: str | None) -> dict | None:
    """First JSON object in a model reply (models sometimes wrap it in prose or ```)."""
    if not text:
        return None
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None


class FallbackChat:
    """Several chat clients, preferred first (MiniMax), backup second (Groq).

    strategy "race" (default): ask all at once; use the preferred answer if it
    arrives within prefer_wait_s, otherwise the first usable answer. Keeps the
    robot's thinking pause short even when the preferred model is slow.
    strategy "sequential": try one after the other.
    """

    def __init__(self, clients: list[ChatClient], strategy: str = "race", prefer_wait_s: float = 3.0):
        self.clients = [c for c in clients if c.available]
        self.strategy = strategy
        self.prefer_wait_s = prefer_wait_s
        self.used = None

    @property
    def available(self) -> bool:
        return bool(self.clients)

    def chat(self, messages, temperature=0.7, deadline_s: float = 8.0) -> str | None:
        if self.strategy == "race" and len(self.clients) > 1:
            return self._race(messages, temperature, deadline_s)
        t_end = time.time() + deadline_s
        for c in self.clients:
            left = t_end - time.time()
            if left < 0.5:
                break
            out = c.chat(messages, temperature, timeout_s=min(c.timeout_s, left))
            if out:
                self.used = c.name
                return out
        self.used = None
        return None


    def _race(self, messages, temperature, deadline_s):
        import threading
        results: dict = {}
        done = threading.Event()

        def ask(c):
            out = c.chat(messages, temperature, timeout_s=min(c.timeout_s, deadline_s))
            results[c.name] = out
            done.set()
        for c in self.clients:
            threading.Thread(target=ask, args=(c,), daemon=True).start()
        t0 = time.time()
        first = self.clients[0].name
        while time.time() - t0 < deadline_s:
            if results.get(first):                                   # preferred model answered
                self.used = first
                return results[first]
            if time.time() - t0 >= self.prefer_wait_s or len(results) == len(self.clients):
                for c in self.clients[1:]:
                    if results.get(c.name):
                        self.used = c.name
                        return results[c.name]
                if len(results) == len(self.clients):
                    break                                            # everyone answered, nothing usable
            done.wait(0.05)
            done.clear()
        self.used = None
        return None


def make_chat(L: dict) -> FallbackChat:
    """Build the chat chain from live.json -> 'llm'."""
    cfg = L.get("llm", {})
    clients = []
    for name in cfg.get("order", ["minimax", "groq"]):
        p = cfg.get(name, {})
        clients.append(ChatClient(name, p.get("base_url", ""), p.get("model", ""), load_key(name),
                                  timeout_s=float(p.get("timeout_s", 8.0)),
                                  json_mode=bool(p.get("json_mode", False)),
                                  max_tokens=int(p.get("max_tokens", 300)), extra=p.get("extra")))
    return FallbackChat(clients, cfg.get("strategy", "race"), float(cfg.get("prefer_wait_s", 3.0)))


# ----------------------------------------------------------------- speech
def norm_lang(lang: str) -> str:
    """Whisper names: 'english', 'swahili', 'swahili (macrolanguage)', 'en', ..."""
    lang = (lang or "").lower()
    if lang.startswith("swahili") or lang == "sw":
        return "sw"
    if lang.startswith("english") or lang == "en":
        return "en"
    return lang


# Whisper's classic inventions on noise / silence (subtitle credits, polite endings).
HALLUCINATIONS = {"thank you", "thank you.", "thanks for watching", "thanks for watching!", "you", "bye",
                  "bye.", "asante", "ご視聴ありがとうございました", "ご視聴ありがとうございました。",
                  "subtitles by the amara.org community", "a classroom discussion in english and kiswahili."}


def normalize(audio: np.ndarray, target_db: float = -6.0, max_gain_db: float = 30.0) -> np.ndarray:
    """Bring quiet speech up before transcription (the robot's mic is low-gain: close speech
    peaks near -35 dBFS). Removes DC, then boosts so the loud part reaches target_db. Only ever
    boosts, capped at max_gain_db so a silent clip is not turned into loud noise."""
    a = audio.reshape(-1).astype(np.float32)
    if a.size == 0:
        return a
    a = a - a.mean()
    peak = float(np.percentile(np.abs(a), 99.5))
    if peak < 1e-5:
        return a
    gain_db = min(max_gain_db, max(0.0, target_db - 20 * np.log10(peak)))
    return np.clip(a * (10 ** (gain_db / 20)), -1, 1)


def to_wav(audio: np.ndarray, sr: int = 16000, normalise: bool = True) -> bytes:
    if normalise:
        audio = normalize(audio)
    pcm = (np.clip(audio.reshape(-1), -1, 1) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def speech_text(j: dict, no_speech_max: float = 0.6) -> str:
    """Whisper 'hears' words in noise (classic: "Thank you.", "you"). Keep only
    segments Whisper itself thinks are speech, and only text with letters."""
    segs = j.get("segments")
    if isinstance(segs, list) and segs:
        text = " ".join(str(sg.get("text", "")).strip() for sg in segs
                        if float(sg.get("no_speech_prob", 0.0)) <= no_speech_max)
    else:
        text = str(j.get("text") or "")
    text = re.sub(r"<\|[^|>]*\|>", "", text)          # stray Whisper tokens like <|de|>
    text = " ".join(text.split())
    return text if any(ch.isalpha() for ch in text) else ""


def repetitive(text: str) -> bool:
    """Whisper's typical failure on accented or unclear speech: the same word over
    and over ("kutoka kutoka kutoka", "mingi, mingi ... mingi"). Real sentences
    rarely repeat one content word 3+ times in a short turn."""
    words = re.findall(r"[^\W\d_]+", text.lower())
    if len(words) < 5:
        return False
    counts = {}
    for w in words:
        if len(w) >= 4:
            counts[w] = counts.get(w, 0) + 1
    top = max(counts.values(), default=0)
    return top >= 3 and top / len(words) >= 0.15


def plausible(text: str, lang: str, duration_s: float) -> bool:
    """Reject transcripts that are almost certainly not what was said:
    a language other than English/Kiswahili (Whisper drifting to Japanese,
    Russian, Tagalog...), a word repeated over and over, or a known
    hallucination on a short clip."""
    if not text:
        return False
    if lang not in ("en", "sw"):
        return False
    if repetitive(text):
        return False
    if duration_s < 3.0 and text.lower().strip(" .!") in {h.strip(" .!") for h in HALLUCINATIONS}:
        return False
    return True


class Transcriber:
    """Groq Whisper. Language is auto-detected per utterance, so English,
    Kiswahili and mixed speech all work without telling it which to expect."""

    def __init__(self, L: dict):
        cfg = L.get("stt", {})
        self.key = load_key(cfg.get("provider", "groq"))
        self.url = cfg.get("base_url", "https://api.groq.com/openai/v1").rstrip("/") + "/audio/transcriptions"
        self.model = cfg.get("model", "whisper-large-v3")
        self.prompt = cfg.get("prompt", "")
        self.timeout_s = float(cfg.get("timeout_s", 8.0))
        self.no_speech_max = float(cfg.get("no_speech_max", 0.6))
        self.last_error = None

    @property
    def available(self) -> bool:
        return bool(self.key)

    def transcribe(self, audio: np.ndarray, sr: int = 16000) -> dict | None:
        """-> {"text", "lang" ('en'/'sw'/other)} or None on failure."""
        if not self.key:
            self.last_error = "no API key"
            return None
        try:
            j = self._request(audio, sr)
            if j is None:
                return None
            lang = norm_lang(str(j.get("language", "")).lower()) or "en"
            text = speech_text(j, self.no_speech_max)
            if lang not in ("en", "sw") and text:
                # accented English (e.g. Nigerian, Ghanaian) is sometimes taken for Yoruba,
                # Portuguese...: try again as English instead of throwing it away
                j2 = self._request(audio, sr, language="en")
                if j2 is not None:
                    lang, text = "en", speech_text(j2, self.no_speech_max)
            if not plausible(text, lang, len(audio) / sr):
                return {"text": "", "lang": lang, "rejected": text}
            return {"text": text, "lang": lang}
        except (requests.RequestException, ValueError) as e:
            self.last_error = str(e)
            log.warning("transcription failed: %s", e)
            return None

    def _request(self, audio, sr, language: str | None = None) -> dict | None:
        data = {"model": self.model, "response_format": "verbose_json", "temperature": "0"}
        if self.prompt:
            data["prompt"] = self.prompt
        if language:
            data["language"] = language
        r = requests.post(self.url, headers={"Authorization": f"Bearer {self.key}"}, data=data,
                          files={"file": ("utt.wav", to_wav(audio, sr), "audio/wav")}, timeout=self.timeout_s)
        if r.status_code != 200:
            self.last_error = f"HTTP {r.status_code}: {r.text[:200]}"
            log.warning("transcription failed: %s", self.last_error)
            return None
        return r.json()
