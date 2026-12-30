"""Token and cost budget: ceilings checked before each send, actual usage recorded after."""

import math
import sys
from typing import Any

from code_runner.halt import Halt
from code_runner.state import RunState


class Budget:
    def __init__(self, max_tokens: int, max_cost: float, state: RunState) -> None:
        self.max_tokens = max_tokens
        self.max_cost = max_cost
        self.state = state
        self._spent_cost: float = state.meta.get("total_cost_usd") or 0.0
        self._cost_unknown = "total_cost_usd" in state.meta and state.meta["total_cost_usd"] is None
        self._warned = self._cost_unknown  # a loaded session with an unknown cost has warned before

    def _warn(self, model: str) -> None:
        if not self._warned:
            print(f"warning: no price for model {model}; cost is unknown, only the token ceiling applies",
                  file=sys.stderr)
            self._warned = True

    def check(self, phase: str, model: str, prompt_tokens: int, max_tokens: int) -> None:
        spent = self.state.meta.get("total_tokens") or 0
        if spent + prompt_tokens + max_tokens > self.max_tokens:
            raise Halt("BUDGET_EXCEEDED", f"{phase} tokens")
        import litellm

        try:
            p, c = litellm.cost_per_token(model=model, prompt_tokens=prompt_tokens, completion_tokens=max_tokens)
        except Exception:  # noqa: BLE001 - any litellm failure means the price is unknown
            self._warn(model)
            return
        if self._spent_cost + p + c > self.max_cost:
            raise Halt("BUDGET_EXCEEDED", f"{phase} cost")

    def record(self, model: str, response: Any, phase: str, status: str = "ok") -> None:
        pt = response.usage.prompt_tokens or 0
        ct = response.usage.completion_tokens or 0
        import litellm

        try:
            cost = litellm.completion_cost(completion_response=response)
            cost = float(cost)
            if not math.isfinite(cost) or cost < 0:
                cost = None
        except Exception:  # noqa: BLE001 - any litellm failure means the price is unknown
            cost = None
        meta = self.state.meta
        meta["total_tokens"] = (meta.get("total_tokens") or 0) + pt + ct
        if cost is None:
            self._warn(model)
            self._cost_unknown = True
        else:
            self._spent_cost += cost
        meta["total_cost_usd"] = None if self._cost_unknown else self._spent_cost
        self.state.save()
        self.state.log_call(phase, model, pt, ct, cost, status)
