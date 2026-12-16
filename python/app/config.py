import json
import os
import tomllib
from pathlib import Path

from dotenv import load_dotenv


PYTHON_ROOT = Path(__file__).resolve().parents[1]


def model_config():
    load_dotenv(PYTHON_ROOT.parent / ".env", override=False)
    model = os.getenv("LLM_MODEL") or os.getenv("DEEPSEEK_MODEL")
    base_url = os.getenv("LLM_BASE_URL") or os.getenv("DEEPSEEK_BASE_URL")
    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")

    if base_url and "deepseek" in base_url.lower() and not model:
        model = "deepseek-chat"

    values = {"model": model, "base_url": base_url, "api_key": api_key}
    if all(values.values()) or os.getenv("USE_CODEX_CONFIG", "1") != "1":
        return values

    root = Path(os.getenv("CODEX_HOME", Path.home() / ".codex"))
    try:
        config = tomllib.loads((root / "config.toml").read_text())
        auth = json.loads((root / "auth.json").read_text())
        provider_name = config.get("model_provider", "openai")
        provider = config.get("model_providers", {}).get(provider_name, {})
        key_name = provider.get("env_key", "")
        defaults = {"model": config.get("model"),
                    "base_url": provider.get("base_url"),
                    "api_key": os.getenv(key_name) or auth.get("OPENAI_API_KEY")}
        return {key: value or defaults[key] for key, value in values.items()}
    except (OSError, ValueError):
        return values
