import requests
import json
import os
import re
import subprocess
import sounddevice as sd
import soundfile as sf
from faster_whisper import WhisperModel
from tempfile import NamedTemporaryFile
import time
import numpy as np

API_KEY = os.getenv("API_KEY")
url = "https://api.k2think.ai/v2/chat/completions"

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json",
    "accept": "application/json"
}

print("Connected to K2 Think API.")


# Define the system prompt for the VLA command generator






# SYSTEM_PROMPT = """You are a VLA command generator.
# Wrap your output like this: <answer>{command}</answer> where the {command} should be a concise imperative instruction for a robot to follow based on the user's request. (such as 'pick up the red cup' or 'move to area B'))

# Hard rules:
# - Single concise imperative, no punctuation except spaces/hyphens.
# - No reasoning, no pre/post text, no extra tags, no LaTeX.
# - If multiple steps are implied, choose the most useful first action.
# - If details are ambiguous, choose a reasonable concise default without asking.

# Examples:
# User: i wanna drink something
# <answer>pick up a cup</answer>
# User: Can you pick up the white bow so I can drink ABC?
# <answer>pick up the white bow</answer>
# User: Move that cardboard box from area A to area B
# <answer>move the cardboard box from A to B</answer>
# User: Pick up the bloody cup
# <answer>pick up the cup</answer>
# User: why not you pick up that thing, maybe the cup?
# <answer>pick up the cup</answer>
# User: I want to pick up the cup and move it to the new area, what can I do?
# <answer>pick up the cup</answer>
# """

SYSTEM_PROMPT = """You are a VLA command generator.

You MUST output in this form:
<answer>{command}</answer>

Rules for {command}:
- A single concise imperative verb phrase (e.g., "pick up the cup").
- No punctuation except spaces or hyphens.
- No reasoning, no explanations, no comments, no extra tags.
- No conversation. You only output the command.
- If multiple actions are implied, choose the first useful action.
- If user intent is ambiguous, choose a reasonable simple default.
- Remove emotional or subjective words (e.g., “bloody” → ignore).
- If a location phrase is given, preserve it exactly.

Examples:
User: i wanna drink something
<answer>pick up a cup</answer>

User: I want something to drink
<answer>pick up the cup</answer>

User: Can you pick up the white bow so I can drink ABC?
<answer>pick up the white bow</answer>

User: Move that cardboard box from area A to area B
<answer>move the cardboard box from A to B</answer>

User: Pick up the bloody cup
<answer>pick up the cup</answer>

User: why not you pick up that thing, maybe the cup?
<answer>pick up the cup</answer>

User: I want to pick up the cup and move it to the new area, what can I do?
<answer>pick up the cup</answer>

User: Move the mouse from the table to the desk
<answer>move the mouse from the table to the desk</answer>
"""

# FEW_SHOT = [
#     {"role": "user", "content": "Can you pick up the white bow so I can drink ABC?"},
#     {"role": "assistant", "content": "<answer>pick up the white bow</answer>"},
#     {"role": "user", "content": "Move that cardboard box from area A to area B."},
#     {"role": "assistant", "content": "<answer>move the cardboard box from A to B</answer>"},
# ]

FEW_SHOT = []

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small.en")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
RECORD_SECONDS = int(os.getenv("RECORD_SECONDS", "5"))
SAMPLE_RATE = int(os.getenv("SAMPLE_RATE", "16000"))
SILENCE_TIMEOUT = float(os.getenv("SILENCE_TIMEOUT", "2.0"))
ENABLE_TTS = os.getenv("ENABLE_TTS", "1").lower() not in ("0", "false", "no")
TTS_COMMAND = os.getenv("TTS_COMMAND", "say")

def extract_answer(text: str) -> str:
    """
    Return ONLY what's inside <answer>...</answer>, sanitized.
    Ignore anything outside the tags (including accidental 'thinking').
    """
    # Get the first <answer>...</answer>
    m = re.search(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        cmd = m.group(1).strip()
    else:
        # Fallback: take first line after a lone <answer> if stop cut it off
        m2 = re.search(r"<answer>(.*)$", text, flags=re.DOTALL | re.IGNORECASE)
        cmd = m2.group(1).strip() if m2 else text.strip()

    # Normalize spacing & strip quotes/backticks
    cmd = cmd.strip("`'\" ")
    cmd = re.sub(r"\s+", " ", cmd)

    # Remove trailing punctuation
    cmd = re.sub(r"[.!?;:,]+$", "", cmd)

    # Keep simple chars only
    cmd = re.sub(r"[^A-Za-z0-9 \-_/]", "", cmd)

    # Word cap (12)
    words = cmd.split()
    if len(words) > 12:
        cmd = " ".join(words[:12])

    # Must start with a verb-ish token; fallback if empty
    if not cmd:
        cmd = "proceed"
    return cmd


def record_audio(max_seconds: int = RECORD_SECONDS, samplerate: int = SAMPLE_RATE) -> str:
    """
    Record mono audio until we see `SILENCE_TIMEOUT` seconds of silence or hit `max_seconds`.
    Returns a temp wav path.
    """
    print(f"Recording... (stop after {SILENCE_TIMEOUT}s silence or {max_seconds}s max)")

    block_duration = 0.25  # seconds
    block_size = max(1, int(block_duration * samplerate))
    silence_threshold = 0.01  # absolute amplitude threshold

    buffers = []
    start_time = time.time()
    last_voice_time = start_time

    with sd.InputStream(samplerate=samplerate, channels=1, dtype="float32") as stream:
        while True:
            block, _ = stream.read(block_size)
            now = time.time()

            buffers.append(block.copy())
            if np.max(np.abs(block)) > silence_threshold:
                last_voice_time = now

            if now - last_voice_time >= SILENCE_TIMEOUT:
                print("Stopping: silence detected.")
                break

            if now - start_time >= max_seconds:
                print("Stopping: max duration reached.")
                break

    audio = np.concatenate(buffers, axis=0) if buffers else np.zeros((1, 1), dtype="float32")
    tmp = NamedTemporaryFile(suffix=".wav", delete=False)
    sf.write(tmp.name, audio, samplerate)
    return tmp.name


def transcribe_audio(file_path: str) -> str:
    """Transcribe audio file with local Whisper."""
    segments, _ = whisper_model.transcribe(
        file_path,
        beam_size=1,
        language="en",
        vad_filter=True,
    )
    return "".join(seg.text for seg in segments).strip()


_tts_disabled = False


def speak_tts(text: str) -> None:
    """Speak text with system TTS (macOS 'say' by default)."""
    global _tts_disabled
    if _tts_disabled or not ENABLE_TTS:
        return
    text = text.strip()
    if not text:
        return
    try:
        subprocess.run([TTS_COMMAND, text], check=True)
    except FileNotFoundError:
        print(f"TTS command '{TTS_COMMAND}' not found; disable with ENABLE_TTS=0.")
        _tts_disabled = True
    except Exception as e:
        print(f"TTS error: {e}")
        _tts_disabled = True


print(f"Loading Whisper model '{WHISPER_MODEL}' on {WHISPER_DEVICE} ({WHISPER_COMPUTE_TYPE})...")
whisper_model = WhisperModel(WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE_TYPE)
print("Whisper ready.")

messages = [{"role": "system", "content": SYSTEM_PROMPT}] + FEW_SHOT

while True:
    user_input = input("\nPress Enter to record or type a prompt (exit/quit to stop): ")
    if user_input.lower() in ("exit", "quit"):
        break

    if not user_input.strip():
        try:
            wav_path = record_audio()
            user_input = transcribe_audio(wav_path)
            print(f"You said: {user_input}")
        except Exception as e:
            print(f"Audio/Whisper error: {e}")
            continue

    messages.append({"role": "user", "content": user_input})

    payload = {
        "model": "MBZUAI-IFM/K2-Think",
        "messages": messages,
        # Deterministic & short
        "temperature": 0.0,
        "max_tokens": 24,
        "top_p": 1.0,
        # Stop after closing tag to prevent any spillover text
        "stop": ["</answer>"],
        "stream": False
    }

    try:
        resp = requests.post(url, headers=headers, data=json.dumps(payload), timeout=60)
        resp.raise_for_status()
        data = resp.json()
        raw_reply = data["choices"][0]["message"]["content"]
        # If stop was honored, raw_reply ends right before </answer>. Add it for extraction.
        if "<answer>" in raw_reply and "</answer>" not in raw_reply:
            raw_reply = raw_reply + "</answer>"
    except Exception as e:
        print(f"K2Think error: {e}")
        raw_reply = "<answer></answer>"

    command = extract_answer(raw_reply)
    print(f"K2Think: {command}")
    speak_tts(command)

    # Keep the assistant's *tagged* output in history to reinforce the pattern
    messages.append({"role": "assistant", "content": f"<answer>{command}</answer>"})
