import asyncio
import hashlib
import json
import os
from contextlib import suppress
from pathlib import Path

GEMMA = "google/gemma-4-26B-A4B-it"
GEMMA_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
NEBIUS = "deepseek-ai/DeepSeek-V4-Pro-0813"
CONTEXT_TOKENS = 1_048_576
NEBIUS_CAP = 12_000_000_000
TRIAL_MIN_SCORED = 27
SESSION_SECONDS = 25 * 60
INPUT_RATE, CACHE_RATE, OUTPUT_RATE = 1320, 40, 3960
RECIPE = "examples/grpo/environmental/gemma4/vllm/gemma4-26b-a4b-ci-maintainer-lora-ep1.yaml"
TEMPLATE = "jinja-templates/gemma4/gemma4-reasoning-effort.jinja"
MOUNT = Path("/root/trial/input")
OUTPUT = Path("/root/trial/out")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=True, sort_keys=True, allow_nan=False) + "\n").encode()


def write_json(path, value):
    path.write_bytes(encoded(value))


def read_rows(path):
    return list(map(json.loads, path.read_bytes().splitlines()))


def arm_seed(check, case):
    seed = hashlib.sha256(f"stage23-dec08/check-{check}/{case}".encode()).digest()
    return int.from_bytes(seed[:4], "big") & 0x7FFFFFFF


def nebius_body(messages, tools, max_tokens, seed):
    return {
        "model": NEBIUS,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "reasoning_effort": "low",
        "max_completion_tokens": max_tokens,
        "service_tier": "default",
        "store": False,
        "extra_body": {"seed": seed},
    }


def reasoning_status(present, tool_calls):
    if present:
        return "present"
    return "missing_tool_call" if tool_calls else "missing"


def usage_cost(usage, max_tokens):
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    if type(prompt) is not int or not 0 <= prompt <= CONTEXT_TOKENS:
        raise ValueError("missing or unbounded provider prompt usage")
    if type(completion) is not int or not 0 <= completion <= max_tokens:
        raise ValueError("missing or unbounded provider completion usage")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is None:
        cached = 0
    if type(cached) is not int or not 0 <= cached <= prompt:
        raise ValueError("invalid provider cached-token usage")
    return (prompt - cached) * INPUT_RATE + cached * CACHE_RATE + completion * OUTPUT_RATE


def request_bound(max_tokens):
    if type(max_tokens) is not int or not 1 <= max_tokens <= 8192:
        raise ValueError("invalid request completion limit")
    return CONTEXT_TOKENS * INPUT_RATE + max_tokens * OUTPUT_RATE


class RequestError(RuntimeError):
    pass


async def request(client, path, body, timeout):
    response = await client.post(path, json=body, timeout=timeout)
    if not response.is_success:
        error_details = {}
        with suppress(ValueError):
            error_details = response.json().get("error") or {}
        if not isinstance(error_details, dict):
            error_details = {}
        explanation = str(error_details.get("message", ""))
        known = [key for key in ("reasoning_content", "reasoning_effort", "thinking_token_budget", "max_completion_tokens",
                                "context length", "rate limit", "seed") if key in explanation.lower()]
        raise RequestError(f"HTTP {response.status_code}; mentioned parameters: {', '.join(known)}")
    return response.json()


async def provider_turn(client, messages, tools, limits, seed, budget, key, trace, parse):
    body = nebius_body(messages, tools, limits.max_tokens, seed)
    serial = await budget.reserve(key, limits.max_tokens)
    trace.update(request_dispatched=True, ledger_request=serial)
    try:
        response = await request(client, "/v1/chat/completions", body, limits.request_timeout)
    except (Exception, asyncio.CancelledError):
        await budget.unknown(serial)
        raise
    try:
        if response.get("service_tier") not in (None, "default"):
            raise RequestError("Nebius returned a different tier")
        cost = await budget.settle(serial, response.get("usage") or {}, limits.max_tokens) / 1e9
        if response.get("model") != NEBIUS:
            raise RequestError("Nebius returned a different model")
        gen = parse(response, limits)
        raw = response["choices"][0]
        usage = response.get("usage") or {}
        raw_thought = {key: raw["message"][key] for key in ("reasoning", "reasoning_content", "reasoning_details")
                       if key in raw["message"]}
        trace.update(request_id=response.get("id"), provider_model=response.get("model"),
                     finish_reason=gen.finish_reason, raw_finish_reason=raw.get("finish_reason"),
                     stop_reason=raw.get("stop_reason"), usage=usage, cost_usd=cost, raw_thinking=raw_thought,
                     reasoning_chars=len(gen.reasoning), reasoning_present=bool(gen.reasoning.strip()),
                     turn_tokens=gen.tokens, provider_tool_calls=len(gen.tool_calls), service_tier=response.get("service_tier"))
        if type(usage.get("completion_tokens")) is not int or type(usage.get("prompt_tokens")) is not int:
            raise RequestError("provider response did not report usage")
        trace["reasoning_status"] = reasoning_status(trace["reasoning_present"], gen.tool_calls)
    except Exception:
        await budget.stop()
        raise
    if gen.finish_reason == "abort":
        raise RequestError("provider aborted generation")
    return gen


class BudgetStop(RuntimeError):
    pass


class NebiusBudget:
    def __init__(self, path, cap=NEBIUS_CAP):
        self.path = path
        self.cap = cap
        self.settled = 0
        self.unknown_nusd = 0
        self.held = {}
        self.stopped = False
        self.new_id = 0
        self.changed = asyncio.Condition()
        self.recovered = False
        if path.exists():
            for item in read_rows(path):
                serial = item["serial"]
                self.new_id = max(self.new_id, serial)
                if item["event"] == "reserve":
                    self.held[serial] = item["bound_nusd"]
                elif item["event"] == "unknown":
                    self.unknown_nusd += self.held.pop(serial)
                elif item["event"] == "settle":
                    held = self.held.pop(serial)
                    if not 0 <= item["charge_nusd"] <= held:
                        raise ValueError("corrupt saved cost ledger")
                    self.settled += item["charge_nusd"]
                else:
                    raise ValueError("unknown saved cost ledger event")
            self.recovered = bool(self.new_id)
            self.stopped = bool(self.held)
            if self.committed > cap:
                raise ValueError("saved cost ledger exceeds cap")

    @property
    def committed(self):
        return self.settled + self.unknown_nusd + sum(self.held.values())

    def append(self, item):
        with self.path.open("ab", buffering=0) as stream:
            stream.write(encoded(item))
            os.fsync(stream.fileno())

    async def reserve(self, key, max_tokens):
        bound = request_bound(max_tokens)
        async with self.changed:
            while not self.stopped and self.committed + bound > self.cap:
                if self.settled + self.unknown_nusd + bound > self.cap:
                    raise BudgetStop("Nebius budget cannot cover the next request")
                await self.changed.wait()
            if self.stopped:
                raise BudgetStop("Nebius dispatch stopped after an unresolved or invalid request")
            self.new_id += 1
            self.append({"event": "reserve", "serial": self.new_id, "request": key, "max_completion_tokens": max_tokens,
                             "bound_nusd": bound})
            self.held[self.new_id] = bound
            return self.new_id

    async def settle(self, serial, usage, max_tokens):
        cost = usage_cost(usage, max_tokens)
        async with self.changed:
            if cost > self.held[serial]:
                raise ValueError("provider usage exceeds request reservation")
            self.append({"event": "settle", "serial": serial, "charge_nusd": cost, "usage": usage})
            self.held.pop(serial)
            self.settled += cost
            self.changed.notify_all()
        return cost

    async def stop(self):
        async with self.changed:
            write_json(self.path.with_name("provider-invalid.json"), {"serial": self.new_id})
            self.stopped = True
            self.changed.notify_all()

    async def unknown(self, serial):
        async with self.changed:
            self.append({"event": "unknown", "serial": serial})
            self.unknown_nusd += self.held.pop(serial)
            self.changed.notify_all()

    def stats(self):
        return {
            "cap_usd": self.cap / 1e9,
            "accounted_usd": self.settled / 1e9,
            "unknown_max_usd": self.unknown_nusd / 1e9,
            "in_flight_or_unresolved_usd": sum(self.held.values()) / 1e9,
            "committed_upper_usd": self.committed / 1e9,
            "reservations": self.new_id,
            "unresolved_requests": len(self.held),
        }
