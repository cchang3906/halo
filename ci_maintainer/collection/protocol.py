import asyncio
import hashlib
import itertools
import json
import os
import random
import time
from contextlib import suppress
from pathlib import Path

try:
    import httpx
except ImportError:
    httpx = None

GEMMA = "google/gemma-4-26B-A4B-it"
GEMMA_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
NEBIUS = "deepseek-ai/DeepSeek-V4-Pro-0813"
CONTEXT_TOKENS = 1_048_576
NEBIUS_CAP = 12_000_000_000
TRIAL_MIN_SCORED = 27
SESSION_SECONDS = 25 * 60
MAX_RETRY_WAIT_SECONDS = 10
OVERLOAD_RETRIES = 4
TOKEN_WINDOW_SECONDS = 60
TOKEN_LIMIT_SHARE = 0.9
INPUT_RATE, CACHE_RATE, OUTPUT_RATE = 1320, 132, 3960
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


def nebius_body(messages, tools, max_tokens, seed, single_call=False):
    return {
        "model": NEBIUS,
        "messages": messages,
        **({"tools": tools, "tool_choice": "auto", **({"parallel_tool_calls": False} if single_call else {})}
           if tools is not None else {}),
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


class ProviderHTTPError(RequestError):
    def __init__(self, status, known, retry_after, data):
        super().__init__(f"HTTP {status}; mentioned parameters: {', '.join(known)}")
        self.status = status
        if status == 429:
            self.retry_after = int(retry_after) if retry_after.isdecimal() else TOKEN_WINDOW_SECONDS
        else:
            self.retry_after = min(int(retry_after), MAX_RETRY_WAIT_SECONDS) if retry_after.isdecimal() else 1
        self.usage = data.get("usage")
        route = data.get("model")
        standard = data.get("service_tier") in (None, "default")
        zero_usage = isinstance(self.usage, dict) and self.usage.get("prompt_tokens") == self.usage.get("completion_tokens") == 0
        self.can_price = zero_usage or (route == NEBIUS and standard)
        self.rejected = (status in (429, 529) and route in (None, NEBIUS) and standard
                         and not data.get("choices") and (self.usage is None or zero_usage))


async def request(client, path, body, timeout):
    response = await client.post(path, json=body, timeout=timeout)
    if not response.is_success:
        data = {}
        with suppress(ValueError):
            data = response.json()
        if not isinstance(data, dict):
            data = {}
        error_details = data.get("error")
        if not isinstance(error_details, dict):
            error_details = {}
        explanation = str(error_details.get("message", ""))
        known = [key for key in ("reasoning_content", "reasoning_effort", "thinking_token_budget", "max_completion_tokens",
                                "context length", "rate limit", "seed") if key in explanation.lower()]
        raise ProviderHTTPError(response.status_code, known, response.headers.get("retry-after", ""), data)
    return response.json(), response.headers


async def provider_turn(client, messages, tools, limits, seed, budget, key, trace, parse, single_call=False,
                        prompt_tokens=0):
    if httpx is None:
        raise ImportError("live collection requires httpx")
    body = nebius_body(messages, tools, limits.max_tokens, seed, single_call)
    for attempt in itertools.count():
        serial = await budget.reserve(key, limits.max_tokens, prompt_tokens)
        if attempt:
            if "retry_of" in trace:
                trace.setdefault("earlier_retries", []).append(trace["retry_of"])
            trace["retry_of"] = trace["ledger_request"]
        trace.update(request_dispatched=True, ledger_request=serial)
        try:
            response, headers = await request(client, "/v1/chat/completions", body, limits.request_timeout)
            break
        except (ProviderHTTPError, httpx.TransportError, TimeoutError) as exc:
            status = exc.status if isinstance(exc, ProviderHTTPError) else None
            if isinstance(exc, ProviderHTTPError) and exc.can_price and exc.usage is not None:
                try:
                    await budget.settle(serial, exc.usage, limits.max_tokens)
                except (ValueError, AttributeError):
                    await budget.unknown(serial)
            elif isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)):
                await budget.release(serial, "not_sent")
            elif isinstance(exc, ProviderHTTPError) and exc.rejected:
                await budget.release(serial, f"http_{status}")
            else:
                await budget.unknown(serial)
            overload = status == 529 and exc.rejected
            limited = status == 429 and exc.rejected
            if ((attempt >= (OVERLOAD_RETRIES if overload else 1) and not limited)
                    or status not in (None, 429, 500, 502, 503, 504, 529)):
                raise
            trace["retry_reason"] = f"HTTP {status}" if status else type(exc).__name__
            wait = exc.retry_after if isinstance(exc, ProviderHTTPError) else 1
            if overload:
                backoff = min(2 ** (attempt + 1), MAX_RETRY_WAIT_SECONDS)
                wait = max(wait, random.uniform(backoff / 2, backoff))
            await asyncio.sleep(wait)
        except (Exception, asyncio.CancelledError):
            await budget.unknown(serial)
            raise
    try:
        if "x-ratelimit-limit-tokens" in headers:
            budget.token_limit = int(headers["x-ratelimit-limit-tokens"])
        if not isinstance(response, dict):
            raise RequestError("unreadable provider reply")
        if response.get("service_tier") not in (None, "default"):
            raise RequestError("Nebius returned a different tier")
        if response.get("model") != NEBIUS:
            raise RequestError("Nebius returned a different model")
        cost = await budget.settle(serial, response.get("usage") or {}, limits.max_tokens) / 1e9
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
    except (Exception, asyncio.CancelledError):
        if serial in budget.held:
            await budget.unknown(serial)
        raise
    if gen.finish_reason == "abort":
        raise RequestError("provider aborted generation")
    return gen


class BudgetStop(RuntimeError):
    pass


class NebiusBudget:
    def __init__(self, path, cap=NEBIUS_CAP, *, dispatch_cutoff=None):
        self.path = path
        self.cap = cap
        self.dispatch_cutoff = dispatch_cutoff
        self.settled = 0
        self.unknown_nusd = 0
        self.held = {}
        self.stopped = False
        self.new_id = 0
        self.changed = asyncio.Condition()
        self.recovered = False
        self.token_limit = None
        self.sent = {}
        if path.exists():
            for item in read_rows(path):
                serial = item["serial"]
                self.new_id = max(self.new_id, serial)
                if item["event"] == "reserve":
                    self.held[serial] = item["bound_nusd"]
                elif item["event"] == "release":
                    if item["reason"] not in {"not_sent", "http_429", "http_529"}:
                        raise ValueError("invalid request release")
                    self.held.pop(serial)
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

    @property
    def at_dispatch_cutoff(self):
        return self.dispatch_cutoff is not None and self.settled + self.unknown_nusd >= self.dispatch_cutoff

    def append(self, item):
        with self.path.open("ab", buffering=0) as stream:
            stream.write(encoded(item))
            os.fsync(stream.fileno())

    def token_pause(self, tokens):
        now = time.monotonic()
        recent = [(start, count) for start, count in self.sent.values() if now - start < TOKEN_WINDOW_SECONDS]
        if (self.token_limit is None or not recent
                or sum(count for _, count in recent) + tokens <= self.token_limit * TOKEN_LIMIT_SHARE):
            return 0
        return min(start for start, _ in recent) + TOKEN_WINDOW_SECONDS - now

    async def reserve(self, key, max_tokens, tokens=0):
        bound = request_bound(max_tokens)
        async with self.changed:
            while True:
                if self.stopped:
                    raise BudgetStop("Nebius dispatch stopped after an unresolved or invalid request")
                if self.at_dispatch_cutoff:
                    raise BudgetStop("Nebius dispatch cutoff reached")
                pause = self.token_pause(tokens)
                if self.committed + bound <= self.cap and not pause:
                    break
                if self.settled + self.unknown_nusd + bound > self.cap:
                    raise BudgetStop("Nebius budget cannot cover the next request")
                with suppress(TimeoutError):
                    await asyncio.wait_for(self.changed.wait(), pause or None)
            self.new_id += 1
            self.append({"event": "reserve", "serial": self.new_id, "request": key, "max_completion_tokens": max_tokens,
                             "bound_nusd": bound})
            self.held[self.new_id] = bound
            self.sent[self.new_id] = (time.monotonic(), tokens)
            return self.new_id

    async def settle(self, serial, usage, max_tokens):
        cost = usage_cost(usage, max_tokens)
        async with self.changed:
            if cost > self.held[serial]:
                raise ValueError("provider usage exceeds request reservation")
            self.append({"event": "settle", "serial": serial, "charge_nusd": cost, "usage": usage})
            self.held.pop(serial)
            self.settled += cost
            self.sent[serial] = (self.sent[serial][0], usage["prompt_tokens"] + usage["completion_tokens"])
            self.changed.notify_all()
        return cost

    async def release(self, serial, reason):
        async with self.changed:
            self.append({"event": "release", "serial": serial, "reason": reason})
            self.held.pop(serial)
            del self.sent[serial]
            self.changed.notify_all()

    async def unknown(self, serial):
        async with self.changed:
            self.append({"event": "unknown", "serial": serial})
            self.unknown_nusd += self.held.pop(serial)
            self.changed.notify_all()

    def stats(self):
        return {
            "cap_usd": self.cap / 1e9,
            **({"dispatch_cutoff_usd": self.dispatch_cutoff / 1e9, "dispatch_cutoff_reached": self.at_dispatch_cutoff}
               if self.dispatch_cutoff is not None else {}),
            "accounted_usd": self.settled / 1e9,
            "unknown_max_usd": self.unknown_nusd / 1e9,
            "in_flight_or_unresolved_usd": sum(self.held.values()) / 1e9,
            "committed_upper_usd": self.committed / 1e9,
            "reservations": self.new_id,
            "unresolved_requests": len(self.held),
        }
