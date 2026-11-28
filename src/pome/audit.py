"""Adaptive audit: reputation-scheduled verification (docs/03, speeds 2–3).

The auditor decides, per response, whether to run full independent
verification now (on-demand), with probability proportional to node
reputation (speed 2), or never (trusting the envelope alone is NOT an
option — speed 1 deterrence only). Economics from docs/03: rational honesty
holds when S >= Delta/(s+a); the audit scheduler implements s (and a via
on-demand flags).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass(frozen=True)
class AuditPolicy:
    initial_rate: float = 0.20  # s0 for an unknown operator
    min_rate: float = 0.02
    decay: float = 0.7  # multiply per `window` clean responses
    window: int = 100  # clean responses between decays
    max_rate: float = 1.0


@dataclass
class OperatorState:
    clean: int = 0
    rate: float = 0.0


@dataclass
class Auditor:
    """Reputation-adaptive audit scheduler (client side)."""

    policy: AuditPolicy = field(default_factory=AuditPolicy)
    operators: dict[str, OperatorState] = field(default_factory=dict)

    def state(self, operator: str) -> OperatorState:
        st = self.operators.get(operator)
        if st is None:
            st = OperatorState(rate=self.policy.initial_rate)
            self.operators[operator] = st
        return st

    def should_audit(self, operator: str, force: bool = False) -> bool:
        if force:
            return True
        return random.random() < self.state(operator).rate

    def on_clean(self, operator: str) -> None:
        st = self.state(operator)
        st.clean += 1
        if st.clean >= self.policy.window:
            st.clean = 0
            st.rate = max(self.policy.min_rate, st.rate * self.policy.decay)

    def on_violation(self, operator: str) -> None:
        st = self.state(operator)
        st.clean = 0
        st.rate = self.policy.max_rate
