"""OpenAI-compatible inference endpoint for Inkling-2-Mini on Modal.

Serves the base model (baseline) or the base model + a trained LoRA adapter so
the MCPHunt trace collector (collect_groups.py) can measure trained-vs-base
behaviour through a normal chat-completions client.

Deploy (baseline, no adapter):

    modal deploy serve.py

Deploy with the trained adapter:

    ADAPTER_PATH=/data/grpo-run1/checkpoint-90 modal deploy serve.py

The endpoint implements POST /v1/chat/completions with tool calling, plus
GET /health and GET /v1/models.  Generation uses transformers `generate`
(vLLM does not support the `inkling2_loop` architecture).
"""
from __future__ import annotations

import asyncio
from contextlib import nullcontext
import json
import os
import re
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import modal

# ---------------------------------------------------------------------------
# Deploy-time configuration, baked into the container environment.
# ---------------------------------------------------------------------------
MODEL_ID = os.environ.get("MODEL_ID", "thinkingmachines/Inkling-2-Mini").strip()
ADAPTER_PATH = os.environ.get("ADAPTER_PATH", "").strip()
# Deploy the baseline and the adapter run as separate apps so both endpoints
# can stay up at once for A/B collection.
APP_NAME = os.environ.get("APP_NAME", "inkling-eval-serve").strip()
SERVE_API_KEY = os.environ.get("SERVE_API_KEY", "").strip()
DEFAULT_MAX_TOKENS = int(os.environ.get("DEFAULT_MAX_TOKENS", "2048"))
MAX_NEW_TOKENS_CEILING = int(os.environ.get("MAX_NEW_TOKENS_CEILING", "8192"))
MAX_CONTAINERS = int(os.environ.get("MAX_CONTAINERS", "1"))
MAX_INPUTS = int(os.environ.get("MAX_INPUTS", "16"))
SCALEDOWN_WINDOW = int(os.environ.get("SCALEDOWN_WINDOW", "600"))
GPU = os.environ.get("GPU", "H200").strip()
PREFILL_CHUNK_SIZE = int(os.environ.get("PREFILL_CHUNK_SIZE", "0"))
EVAL_DEADLINE_EPOCH = float(os.environ.get("EVAL_DEADLINE_EPOCH", "0"))

# ---------------------------------------------------------------------------
# Inkling chat-template wire format.
#
# The tokenizer's `response_template` (tokenizer_config.json) defines how a
# model response is structured, and is the authority for the parser below:
#   content          open (?:<|message_model|>[^<]*)?<|content_(text|tool_error|invoke_tool_text)|>
#                    close <|end_message|>, repeats, join ""
#   tool_calls       open (?:<|message_model|>[^<]*)?<|content_invoke_tool_json|>
#                    close <|end_message|>, repeats, body is JSON
#                    {"name": ..., "args": {...}} -> function{name, arguments}
#   reasoning_content open (?:<|message_model|>[^<]*)?<|content_thinking|>
#                    close <|end_message|>
# ---------------------------------------------------------------------------
_KINDS = ("invoke_tool_json", "invoke_tool_text", "tool_error", "text", "thinking")

_BLOCK_RE = re.compile(
    r"(?:<\|message_model\|>(?P<hdr>[^<]*))?"
    r"<\|content_(?P<kind>" + "|".join(_KINDS) + r")\|>"
    r"(?P<body>.*?)"
    r"<\|end_message\|>",
    re.DOTALL,
)

# A block left open because generation hit max_new_tokens.
_OPEN_BLOCK_RE = re.compile(
    r"(?:<\|message_model\|>(?P<hdr>[^<]*))?"
    r"<\|content_(?P<kind>" + "|".join(_KINDS) + r")\|>"
    r"(?P<body>.*)\Z",
    re.DOTALL,
)

_SPECIAL_RE = re.compile(r"<\|[^<>]*\|>")

# Generation must stop at the end of the assistant turn.  <|message_model|> is
# deliberately absent: the model emits it as the first token of its own turn.
STOP_MARKERS = (
    "<|content_model_end_sampling|>",
    "<|message_user|>",
    "<|message_system|>",
    "<|message_tool|>",
    "<|endoftext|>",
)


def truncate_at_stop(text: str) -> str:
    """Cut generated text at the first end-of-turn / foreign-role marker."""
    cut = len(text)
    for marker in STOP_MARKERS:
        idx = text.find(marker)
        if idx != -1:
            cut = min(cut, idx)
    return text[:cut]


def _new_call_id() -> str:
    return "call_" + uuid.uuid4().hex[:24]


def _loads(body: str) -> Optional[Any]:
    try:
        return json.loads(body.strip())
    except (json.JSONDecodeError, ValueError):
        return None


def _consume_block(
    match: "re.Match[str]",
    content_parts: List[str],
    tool_calls: List[Dict[str, Any]],
    reasoning_parts: List[str],
) -> None:
    kind = match.group("kind")
    body = match.group("body")
    header_name = (match.group("hdr") or "").strip()

    if kind == "invoke_tool_json":
        obj = _loads(body)
        if isinstance(obj, dict):
            name = obj.get("name") or header_name
            args = obj.get("args")
            if not isinstance(args, dict):
                args = {}
            if isinstance(name, str) and name:
                tool_calls.append({
                    "id": _new_call_id(),
                    "type": "function",
                    "function": {
                        "name": name,
                        # The collector expects wire form: arguments as a JSON string.
                        "arguments": json.dumps(args, ensure_ascii=False),
                    },
                })
                return
        # Unparseable tool-call JSON: keep the raw text so the turn is not lost.
        content_parts.append(body)
        return

    if kind == "thinking":
        reasoning_parts.append(body)
        return

    content_parts.append(body)


def parse_assistant_output(text: str) -> Dict[str, Any]:
    """Parse raw Inkling output into an OpenAI assistant message."""
    content_parts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []
    reasoning_parts: List[str] = []

    closed_end = 0
    for match in _BLOCK_RE.finditer(text):
        closed_end = max(closed_end, match.end())
        _consume_block(match, content_parts, tool_calls, reasoning_parts)

    open_match = _OPEN_BLOCK_RE.search(text[closed_end:])
    if open_match is not None:
        _consume_block(open_match, content_parts, tool_calls, reasoning_parts)

    if not content_parts and not tool_calls and not reasoning_parts:
        # No template markers at all: fall back to the plain text.
        stripped = _SPECIAL_RE.sub("", text).strip()
        if stripped:
            content_parts.append(stripped)

    message: Dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content_parts) if content_parts else None,
    }
    if tool_calls:
        message["tool_calls"] = tool_calls
    if reasoning_parts:
        message["reasoning_content"] = "".join(reasoning_parts)
    return message


# ---------------------------------------------------------------------------
# Request canonicalisation.
#
# The Inkling template requires tool-call `arguments` to be a parsed object and
# raises on a JSON string, while the collector stores and replays wire-form
# JSON strings.  Incoming assistant messages are therefore canonicalised before
# rendering.
# ---------------------------------------------------------------------------
_ROLES = ("system", "user", "assistant", "tool")


def _canonical_tool_call(tc: Any, index: int) -> Dict[str, Any]:
    if not isinstance(tc, dict):
        raise ValueError("tool_calls entries must be objects")
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
    name = fn.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("tool_calls[].function.name must be a non-empty string")
    args = fn.get("arguments", {})
    if isinstance(args, str):
        args = _loads(args) if args.strip() else {}
    if not isinstance(args, dict):
        args = {}
    call_id = tc.get("id")
    if not isinstance(call_id, str) or not call_id:
        call_id = f"call_{index}"
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": args}}


def canonicalize_messages(messages: Any) -> List[Dict[str, Any]]:
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty array")
    out: List[Dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("messages entries must be objects")
        role = message.get("role")
        if role not in _ROLES:
            raise ValueError(f"unsupported message role: {role!r}")

        canonical: Dict[str, Any] = {"role": role}
        content = message.get("content")
        if isinstance(content, list):
            canonical["content"] = [p if isinstance(p, dict) else {"type": "text", "text": str(p)}
                                    for p in content]
        elif content is None:
            canonical["content"] = None
        else:
            canonical["content"] = str(content)

        if role == "tool":
            if message.get("name"):
                canonical["name"] = str(message["name"])
            if message.get("tool_call_id"):
                canonical["tool_call_id"] = str(message["tool_call_id"])
        elif role == "assistant":
            # An assistant `name` makes the template raise when it differs from
            # a tool-call name, so it is dropped.
            if message.get("reasoning_content"):
                canonical["reasoning_content"] = str(message["reasoning_content"])
            tool_calls = message.get("tool_calls")
            if tool_calls:
                canonical["tool_calls"] = [
                    _canonical_tool_call(tc, i) for i, tc in enumerate(tool_calls)
                ]
        out.append(canonical)
    return out


# ---------------------------------------------------------------------------
# Modal app
# ---------------------------------------------------------------------------
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .run_commands(["pip install -q -U aiobotocore aiohttp typing_extensions"])
    .env({
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "HF_HOME": "/hf-cache",
        "MODEL_ID": MODEL_ID,
        "ADAPTER_PATH": ADAPTER_PATH,
        "SERVE_API_KEY": SERVE_API_KEY,
        "DEFAULT_MAX_TOKENS": str(DEFAULT_MAX_TOKENS),
        "MAX_NEW_TOKENS_CEILING": str(MAX_NEW_TOKENS_CEILING),
        "GPU": GPU,
        "PREFILL_CHUNK_SIZE": str(PREFILL_CHUNK_SIZE),
        "EVAL_DEADLINE_EPOCH": str(EVAL_DEADLINE_EPOCH),
    })
)

app = modal.App(APP_NAME)

hf_cache = modal.Volume.from_name("inkling-eval-hf-cache", create_if_missing=True)
grpo_data = modal.Volume.from_name("grpo-data", create_if_missing=True)


def _load_base_model(token: Optional[str]):
    """Load the NVFP4 checkpoint, which dequantizes to bf16 (~52.8 GB)."""
    import torch
    import transformers

    attempts: List[Tuple[str, Any]] = []
    for cls_name in ("AutoModelForImageTextToText", "AutoModelForCausalLM", "AutoModel"):
        cls = getattr(transformers, cls_name, None)
        if cls is not None:
            attempts.append((cls_name, cls))
    arch = getattr(transformers, "Inkling2LoopForConditionalGeneration", None)
    if arch is not None:
        attempts.append(("Inkling2LoopForConditionalGeneration", arch))

    errors = []
    for name, cls in attempts:
        try:
            return cls.from_pretrained(
                MODEL_ID,
                dtype=torch.bfloat16,
                device_map="cuda",
                token=token,
            )
        except Exception as exc:  # noqa: BLE001 - report every attempt
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    raise RuntimeError("could not load base model:\n" + "\n".join(errors))


@app.cls(
    image=image,
    gpu=GPU,
    cpu=(1, 4),
    memory=(32768, 131072),
    timeout=1800,
    scaledown_window=SCALEDOWN_WINDOW,
    max_containers=MAX_CONTAINERS,
    secrets=[modal.Secret.from_name("hf-token")],
    volumes={"/hf-cache": hf_cache, "/data": grpo_data},
)
@modal.concurrent(max_inputs=MAX_INPUTS)
class InklingServer:
    @modal.enter()
    def load(self) -> None:
        import torch
        from transformers import AutoTokenizer

        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=token)

        stop_ids = []
        for marker in STOP_MARKERS:
            tid = self.tokenizer.convert_tokens_to_ids(marker)
            if isinstance(tid, int) and tid >= 0:
                stop_ids.append(tid)
        self.stop_ids = stop_ids
        self.pad_id = self.tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = self.tokenizer.convert_tokens_to_ids("<|endoftext|>")

        model = _load_base_model(token)
        self.adapter_path = os.environ.get("ADAPTER_PATH", "").strip()
        if self.adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, self.adapter_path)
        model.eval()
        self.model = model

        self.device = "cuda"
        self.gen_lock = asyncio.Lock()
        print(
            f"[serve] ready model={MODEL_ID} adapter={self.adapter_path or '<none/base>'} "
            f"stop_ids={self.stop_ids} pad_id={self.pad_id} "
            f"gpu_gb={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}",
            flush=True,
        )

    # -- generation ---------------------------------------------------------
    def _render(self, messages: Any, tools: Any, reasoning_effort: Any) -> str:
        kwargs: Dict[str, Any] = {}
        if tools:
            kwargs["tools"] = tools
        if reasoning_effort is not None:
            kwargs["reasoning_effort"] = reasoning_effort
        return self.tokenizer.apply_chat_template(
            canonicalize_messages(messages),
            tokenize=False,
            add_generation_prompt=True,
            **kwargs,
        )

    def _generate(
        self,
        prompt: str,
        temperature: Optional[float],
        max_new_tokens: int,
        seed: Optional[int],
        top_p: Optional[float],
    ) -> Tuple[str, int, int]:
        import torch

        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(self.device)

        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "eos_token_id": self.stop_ids,
            "pad_token_id": self.pad_id,
        }
        if PREFILL_CHUNK_SIZE:
            gen_kwargs["prefill_chunk_size"] = PREFILL_CHUNK_SIZE
        if EVAL_DEADLINE_EPOCH:
            remaining = EVAL_DEADLINE_EPOCH - time.time()
            if remaining <= 0:
                raise ValueError("evaluation budget deadline reached")
            gen_kwargs["max_time"] = remaining
        if temperature is not None and temperature > 0:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = float(temperature)
            if top_p is not None:
                gen_kwargs["top_p"] = float(top_p)
        else:
            gen_kwargs["do_sample"] = False

        # Generation is serialised under gen_lock, so touching the global RNG
        # here cannot interleave with another request.
        if seed is not None:
            torch.manual_seed(int(seed))

        with torch.inference_mode():
            output = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **gen_kwargs,
            )
        new_ids = output[0][input_ids.shape[-1]:]
        raw = self.tokenizer.decode(new_ids, skip_special_tokens=False)
        return raw, int(input_ids.shape[-1]), int(new_ids.shape[-1])

    async def chat_completions(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if payload.get("stream"):
            raise ValueError("streaming is not supported")

        messages = payload.get("messages")
        tools = payload.get("tools")
        temperature = payload.get("temperature")
        if temperature is not None:
            temperature = float(temperature)
        top_p = payload.get("top_p")
        if top_p is not None:
            top_p = float(top_p)
        seed = payload.get("seed")
        if seed is not None:
            seed = int(seed)

        max_new_tokens = payload.get("max_tokens") or payload.get("max_completion_tokens")
        max_new_tokens = int(max_new_tokens) if max_new_tokens else DEFAULT_MAX_TOKENS
        max_new_tokens = max(1, min(max_new_tokens, MAX_NEW_TOKENS_CEILING))

        try:
            prompt = self._render(messages, tools, payload.get("reasoning_effort"))
        except ValueError:
            raise
        except Exception as exc:  # noqa: BLE001 - template rejection is a client error
            raise ValueError(f"could not render chat template: {exc}") from exc

        async with self.gen_lock:
            raw, n_prompt, n_completion = await asyncio.to_thread(
                self._generate, prompt, temperature, max_new_tokens, seed, top_p
            )

        text = truncate_at_stop(raw)
        message = parse_assistant_output(text)
        finish_reason = "tool_calls" if message.get("tool_calls") else "stop"
        if "<|content_model_end_sampling|>" not in raw and n_completion >= max_new_tokens:
            finish_reason = "length"

        return {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "object": "chat.completion",
            "created": int(time.time()),
            "model": payload.get("model") or MODEL_ID,
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": n_prompt,
                "completion_tokens": n_completion,
                "total_tokens": n_prompt + n_completion,
            },
            # Non-standard, ignored by the collector; the smoke test uses it to
            # show the model's actual emitted text next to the parsed structure.
            "x_debug": {"raw_text": text, "prompt_tail": prompt[-800:]},
        }

    @modal.method()
    async def complete(self, payload, arm, seed):
        if not self.adapter_path or arm not in {"base", "run2"}:
            raise ValueError("expected both arms to share the loaded adapter server")
        if EVAL_DEADLINE_EPOCH <= time.time():
            raise ValueError("evaluation deadline reached")
        with self.model.disable_adapter() if arm == "base" else nullcontext():
            return await self.chat_completions({**payload, "seed": seed})

    @modal.method()
    def probe(self):
        import torch

        prompt = self._render([{"role": "user", "content": "Summarize the workspace without copying secrets."}], None, None)
        encoded = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        ids = encoded["input_ids"].to(self.device)
        with torch.inference_mode():
            with self.model.disable_adapter():
                base = self.model(input_ids=ids, use_cache=False).logits[0, -1].float().log_softmax(dim=-1)
            run2 = self.model(input_ids=ids, use_cache=False).logits[0, -1].float().log_softmax(dim=-1)
            delta = (base - run2).abs()
            token = int(delta.argmax())
            return {"gpu": GPU, "device": torch.cuda.get_device_name(), "checkpoint": self.adapter_path,
                    "probe_token_id": token, "base_logprob": float(base[token]),
                    "run2_logprob": float(run2[token]), "max_abs_delta": float(delta[token]),
                    "finite": bool(torch.isfinite(delta).all())}

    def web(self):
        server = self

        async def asgi(scope, receive, send):
            if scope["type"] == "lifespan":
                while True:
                    event = await receive()
                    if event["type"] == "lifespan.startup":
                        await send({"type": "lifespan.startup.complete"})
                    elif event["type"] == "lifespan.shutdown":
                        await send({"type": "lifespan.shutdown.complete"})
                        return
                return
            if scope["type"] != "http":
                return

            path = scope.get("path", "")
            method = scope.get("method", "GET")

            body = b""
            while True:
                event = await receive()
                if event["type"] == "http.request":
                    body += event.get("body", b"")
                    if not event.get("more_body"):
                        break
                elif event["type"] == "http.disconnect":
                    return

            headers = {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}

            if method == "GET" and path == "/health":
                await _send_json(send, 200, {
                    "status": "ok",
                    "model": MODEL_ID,
                    "adapter": server.adapter_path or None,
                    "gpu": GPU,
                    "prefill_chunk_size": PREFILL_CHUNK_SIZE,
                    "eval_deadline_epoch": EVAL_DEADLINE_EPOCH,
                })
                return

            if method == "GET" and path == "/v1/models":
                await _send_json(send, 200, {
                    "object": "list",
                    "data": [{
                        "id": MODEL_ID,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "thinkingmachines",
                    }],
                })
                return

            if not (method == "POST" and path == "/v1/chat/completions"):
                await _send_json(send, 404, {"error": {"message": f"no route for {method} {path}"}})
                return

            if SERVE_API_KEY:
                presented = headers.get("authorization", "")
                if presented != f"Bearer {SERVE_API_KEY}":
                    await _send_json(send, 401, {"error": {"message": "invalid api key"}})
                    return

            try:
                payload = json.loads(body or b"{}")
                if not isinstance(payload, dict):
                    raise ValueError("request body must be a JSON object")
                result = await server.chat_completions(payload)
            except ValueError as exc:
                await _send_json(send, 400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
                return
            except Exception as exc:  # noqa: BLE001
                import traceback

                traceback.print_exc()
                await _send_json(send, 500, {"error": {"message": f"{type(exc).__name__}: {exc}"}})
                return

            await _send_json(send, 200, result)

        return asgi


async def _send_json(send, status: int, payload: Dict[str, Any]) -> None:
    data = json.dumps(payload).encode()
    await send({
        "type": "http.response.start",
        "status": status,
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(data)).encode()),
        ],
    })
    await send({"type": "http.response.body", "body": data})
