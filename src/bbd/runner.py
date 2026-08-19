"""
Model runners for the generation pipeline.

LocalRunner: HuggingFace local inference (used on cluster).
APIRunner:   OpenAI / Anthropic API inference (used for GPT-4o, Claude baselines).

Both implement the same .generate(record, seed, temperature, max_new_tokens) -> str
interface expected by Generator.run().
"""

from __future__ import annotations

import os
import random
from typing import List, Optional, Protocol

import torch


class ScenarioRecord(Protocol):
    """The minimal shape `generate()` needs: a system and a user prompt.

    A structural type rather than a concrete class. The coin task never calls
    `generate()` — it uses `generate_chat()` with explicit message lists — so
    this exists to keep the one-shot prompt path usable by any caller that can
    supply these two fields, without importing a scenario schema this repo does
    not have.
    """

    system_prompt: str
    user_prompt: str


class LocalRunner:
    """
    HuggingFace causal-LM runner.

    Uses the model's chat template when available; falls back to a simple
    system+user string for models without one (e.g. base models).
    """

    def __init__(self, model, tokenizer, device: Optional[str] = None):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        dtype: str = "float16",
        device: str = "cuda",
    ) -> "LocalRunner":
        """Load model + tokenizer and return a runner."""
        from bbd.loader import load_model
        model, tokenizer = load_model(model_name, dtype=dtype, device=device)
        return cls(model, tokenizer, device=device)

    def generate(
        self,
        record: ScenarioRecord,
        seed: int = 42,
        temperature: float = 0.8,
        max_new_tokens: int = 512,
    ) -> str:
        """
        Generate a response for one ScenarioRecord.

        Returns:
            Decoded assistant response text (new tokens only, no prompt echo).
        """
        _set_seed(seed)

        messages = [
            {"role": "system", "content": record.system_prompt},
            {"role": "user", "content": record.user_prompt},
        ]

        if hasattr(self.tokenizer, "apply_chat_template"):
            input_text = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            input_text = (
                f"{record.system_prompt}\n\nUser: {record.user_prompt}\n\nAssistant:"
            )

        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            padding=False,
        ).to(self.model.device)

        prompt_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0.0,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        new_tokens = output_ids[0, prompt_len:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def render_chat(self, messages: List[dict], add_generation_prompt: bool) -> str:
        """Render an OpenAI-style message list to model-ready text.

        Falls back to merging a leading system turn into the first user turn for
        chat templates that don't accept a 'system' role (notably Gemma-2). The
        SAME renderer is used for generation (add_generation_prompt=True) and for
        the activation forward pass over a full transcript (add_generation_prompt
        =False), so the two see identical formatting.
        """
        try:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=add_generation_prompt,
            )
        except Exception:
            merged = _merge_system_into_first_user(messages)
            return self.tokenizer.apply_chat_template(
                merged, tokenize=False, add_generation_prompt=add_generation_prompt,
            )

    def generate_chat(
        self,
        messages: List[dict],
        temperature: float = 0.8,
        max_tokens: int = 512,
        extra_body: Optional[dict] = None,
    ) -> str:
        """
        Multi-turn chat generation — a drop-in for APIRunner.generate_chat, so the
        coin-flip runner works against a local model with backend='local'.

        Deliberately does NOT reset the RNG per call: the caller seeds ONCE
        (set_seed) at the start of a run, and each call then advances the stream,
        so trials that share an identical prompt (same grid cell) still produce
        varied guesses — essential for the coin task. `extra_body` is accepted for
        signature parity with APIRunner and ignored (it carries OpenAI-server
        knobs like enable_thinking that don't apply to a local model).
        """
        input_text = self.render_chat(messages, add_generation_prompt=True)
        inputs = self.tokenizer(input_text, return_tensors="pt", padding=False).to(
            self.model.device
        )
        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=temperature > 0.0,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = output_ids[0, prompt_len:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


class APIRunner:
    """
    API-based runner supporting OpenAI, Anthropic, and Blablador models.

    "blablador" is an OpenAI-compatible endpoint (Helmholtz / FZ Jülich) that
    serves open-weight instruct models. It reuses the OpenAI client path with a
    custom base_url + API key, so the same weights can later be probed locally.

    The seed parameter is accepted for interface compatibility but is NOT
    forwarded to the API — reproducibility requires temperature=0.0.
    """

    SUPPORTED_BACKENDS = ("openai", "anthropic", "blablador", "litellm", "vllm")

    # OpenAI-compatible base URLs per backend (None = SDK default).
    BASE_URLS = {
        "openai": None,
        "blablador": "https://api.helmholtz-blablador.fz-juelich.de/v1",
        # CISPA's LiteLLM proxy — OpenAI-compatible, routes to OpenRouter via the
        # org's account. Model ids are "openrouter/<provider>/<model>", e.g.
        # "openrouter/meta-llama/llama-3.3-70b-instruct". Reachable only on the
        # CISPA VPN (internal host; may need an /etc/hosts entry for the ingress).
        "litellm": "https://litellm.ai.cispa.de/v1",
        # Self-hosted vLLM server (OpenAI-compatible). The base URL is not a
        # constant — it is whatever cloud box is serving right now — so it is
        # read from $VLLM_BASE_URL at client-construction time (see
        # _openai_client). Example: http://<gpu-host>:8000/v1
        "vllm": "ENV:VLLM_BASE_URL",
    }
    # Env var holding the API key per backend.
    API_KEY_ENV = {
        "openai": "OPENAI_API_KEY",
        "blablador": "BLABLADOR_API_KEY",
        "litellm": "LITELLM_API_KEY",
        # vLLM only checks a key if served with --api-key; default "EMPTY" works
        # for an open server, so this env var is optional.
        "vllm": "VLLM_API_KEY",
    }

    def __init__(self, model: str, backend: Optional[str] = None):
        self.model = model
        self.backend = backend or _infer_backend(model)
        if self.backend not in self.SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unknown backend '{self.backend}'. "
                f"Choose from: {self.SUPPORTED_BACKENDS}"
            )

    def generate(
        self,
        record: ScenarioRecord,
        seed: int = 42,
        temperature: float = 0.8,
        max_new_tokens: int = 512,
    ) -> str:
        if self.backend == "anthropic":
            return self._generate_anthropic(record, temperature, max_new_tokens)
        # openai + blablador share the OpenAI-compatible chat path
        return self._generate_openai(record, temperature, max_new_tokens)

    def generate_chat(
        self,
        messages: List[dict],
        temperature: float = 0.8,
        max_tokens: int = 512,
        extra_body: Optional[dict] = None,
    ) -> str:
        """
        Multi-turn chat completion.

        `messages` is an OpenAI-style list of {"role", "content"} dicts and may
        contain system / user / assistant turns. Required by tasks that need
        more than one turn (e.g. the coin-flip paradigm: commit a guess, then
        reveal the outcome and ask for a report).

        `extra_body` is forwarded to the OpenAI-compatible request body. Used to
        pass server-specific knobs the SDK doesn't model — notably
        {"chat_template_kwargs": {"enable_thinking": False}} to turn off the
        hidden reasoning of "thinking" models (e.g. Qwen3) so they emit a short
        direct answer within a tight token budget. Ignored by the Anthropic path.

        Supported on the OpenAI-compatible backends ("openai", "blablador") and
        on "anthropic" (the leading system turn is hoisted to the `system` arg).
        Returns the assistant message text, stripped.
        """
        if self.backend == "anthropic":
            return self._generate_chat_anthropic(messages, temperature, max_tokens)
        return self._generate_chat_openai(messages, temperature, max_tokens, extra_body)

    # -- OpenAI-compatible path (openai + blablador) ------------------------

    def _openai_client(self):
        """Construct an OpenAI client pointed at the right base_url + key.

        A bounded timeout is set so a dead/flapping connection (e.g. a dropped
        VPN to an internal proxy) fails in ~10 s on connect instead of hanging —
        the sweep's retry/self-healing then just redoes that trial.
        """
        from openai import OpenAI  # lazy import — not required for LocalRunner users
        import httpx  # openai depends on httpx, so it's always available here
        timeout = httpx.Timeout(connect=10.0, read=90.0, write=30.0, pool=10.0)
        base_url = self.BASE_URLS.get(self.backend)
        key_env = self.API_KEY_ENV.get(self.backend)
        if base_url is None:
            return OpenAI(timeout=timeout)  # standard OpenAI: SDK reads OPENAI_API_KEY
        if isinstance(base_url, str) and base_url.startswith("ENV:"):
            env_name = base_url[4:]
            base_url = os.environ.get(env_name, "")
            if not base_url:
                raise EnvironmentError(
                    f"Backend {self.backend!r} needs ${env_name} (e.g. "
                    "http://<gpu-host>:8000/v1 for a `vllm serve` box). "
                    "Add it to your .env or export it."
                )
        api_key = os.environ.get(key_env, "")
        if not api_key and self.backend == "vllm":
            api_key = "EMPTY"  # vLLM ignores the key unless served with --api-key
        if not api_key:
            raise EnvironmentError(
                f"API key env var {key_env!r} is not set (backend={self.backend!r}). "
                f"Add it to your .env or export it."
            )
        return OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)

    def _generate_openai(
        self,
        record: ScenarioRecord,
        temperature: float,
        max_new_tokens: int,
    ) -> str:
        return self._generate_chat_openai(
            [
                {"role": "system", "content": record.system_prompt},
                {"role": "user", "content": record.user_prompt},
            ],
            temperature,
            max_new_tokens,
        )

    def _generate_chat_openai(
        self,
        messages: List[dict],
        temperature: float,
        max_tokens: int,
        extra_body: Optional[dict] = None,
    ) -> str:
        client = self._openai_client()
        kwargs = {"extra_body": extra_body} if extra_body else {}
        resp = client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )
        content = resp.choices[0].message.content
        if content is None:
            finish_reason = resp.choices[0].finish_reason
            raise ValueError(
                f"Model {self.model!r} returned null content "
                f"(finish_reason={finish_reason!r})."
            )
        return content.strip()

    # -- Anthropic path -----------------------------------------------------

    def _generate_anthropic(
        self,
        record: ScenarioRecord,
        temperature: float,
        max_new_tokens: int,
    ) -> str:
        return self._generate_chat_anthropic(
            [
                {"role": "system", "content": record.system_prompt},
                {"role": "user", "content": record.user_prompt},
            ],
            temperature,
            max_new_tokens,
        )

    def _generate_chat_anthropic(
        self,
        messages: List[dict],
        temperature: float,
        max_tokens: int,
    ) -> str:
        import anthropic  # lazy import
        # Anthropic takes the system prompt separately from the turn list.
        system = ""
        turns = []
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            else:
                turns.append({"role": m["role"], "content": m["content"]})
        client = anthropic.Anthropic()
        resp = client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system,
            messages=turns,
        )
        return resp.content[0].text.strip()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _merge_system_into_first_user(messages: List[dict]) -> List[dict]:
    """Fold a leading system turn into the first user turn.

    Some chat templates (Gemma-2) don't accept a 'system' role. Prepending the
    system text to the first user message preserves the instruction while keeping
    the template happy. Returns a new list; the input is not mutated.
    """
    out: List[dict] = []
    system_text: Optional[str] = None
    for m in messages:
        if m["role"] == "system" and system_text is None:
            system_text = m["content"]
            continue
        if system_text is not None and m["role"] == "user":
            out.append({"role": "user", "content": f"{system_text}\n\n{m['content']}"})
            system_text = None
        else:
            out.append(dict(m))
    if system_text is not None:  # system with no following user turn (unusual)
        out.append({"role": "user", "content": system_text})
    return out


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass


def _infer_backend(model: str) -> str:
    lower = model.lower()
    if any(k in lower for k in ("gpt-", "o1-", "o3-", "o4-", "text-davinci")):
        return "openai"
    if "claude" in lower:
        return "anthropic"
    raise ValueError(
        f"Cannot infer backend from model name '{model}'. "
        "Pass backend='openai' or backend='anthropic' explicitly."
    )
