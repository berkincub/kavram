"""
agi_strategy_core.py
====================

High-capability Agentic decision core for facility defense.

Design goals
------------
1) Stay deterministic by default (same input -> same output) while supporting
   controlled stochastic exploration.
2) Fuse statistical, causal, and systems-thinking signals in one place.
3) Provide explainable decisions suitable for operator and audit review.
4) Integrate with existing pivot-style orchestration without forcing a rewrite.

The module intentionally uses only stdlib to keep runtime footprint compact.
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Tuple
import math
import random
import statistics
import time


# ---------------------------------------------------------------------------
# Domain primitives
# ---------------------------------------------------------------------------

STRATEGY_CONTAINMENT = "CONTAINMENT_FIRST"
STRATEGY_MAINTENANCE = "MAINTENANCE_FIRST"
STRATEGY_OBSERVE = "OBSERVE_AND_ENRICH"
STRATEGY_NOMINAL = "NOMINAL_MONITOR"

ALL_STRATEGIES = [
    STRATEGY_CONTAINMENT,
    STRATEGY_MAINTENANCE,
    STRATEGY_OBSERVE,
    STRATEGY_NOMINAL,
]


@dataclass
class SignalSnapshot:
    """
    Unified signal frame for one decision tick.

    Parameters are normalized where possible:
    - risk-like values expected in [0, 1]
    - entropy expected in [0, 1] when provided
    """

    timestamp: float
    flagged_count: int
    total_nodes: int
    max_score: float
    mean_score: float
    score_std: float
    spread_ratio: float
    severity_entropy: float
    drift_probability: float
    uncertainty: float
    impact_bias_ratio: float
    context: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CausalHypothesis:
    """
    A compact representation of a causal explanation.
    """

    name: str
    likelihood: float
    affected_scope: float
    controllability: float
    confidence: float
    narrative: str


@dataclass
class PolicyScore:
    """
    Score card for a candidate strategy.
    """

    strategy: str
    utility: float
    expected_loss: float
    expected_recovery: float
    confidence: float
    diagnostics: Dict[str, float] = field(default_factory=dict)


@dataclass
class AGIPivotDecision:
    """
    Final decision object consumed by orchestration layer.
    """

    strategy: str
    reason: str
    confidence: float
    utility: float
    risk: float
    uncertainty: float
    hypotheses: List[CausalHypothesis]
    policy_scores: List[PolicyScore]
    meta: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Utility and numerical helpers
# ---------------------------------------------------------------------------

def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def logistic(x: float, k: float = 1.0, x0: float = 0.0) -> float:
    z = -k * (x - x0)
    if z > 60:
        return 0.0
    if z < -60:
        return 1.0
    return 1.0 / (1.0 + math.exp(z))


def safe_mean(values: Sequence[float], default: float = 0.0) -> float:
    return statistics.fmean(values) if values else default


def safe_std(values: Sequence[float], default: float = 0.0) -> float:
    if len(values) < 2:
        return default
    try:
        return statistics.pstdev(values)
    except statistics.StatisticsError:
        return default


def percentile(values: Sequence[float], q: float, default: float = 0.0) -> float:
    if not values:
        return default
    arr = sorted(values)
    q = clamp(q, 0.0, 1.0)
    idx = (len(arr) - 1) * q
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return arr[lo]
    frac = idx - lo
    return arr[lo] * (1.0 - frac) + arr[hi] * frac


def normalized_entropy(probabilities: Sequence[float]) -> float:
    p = [x for x in probabilities if x > 1e-12]
    if not p:
        return 0.0
    h = -sum(x * math.log2(x) for x in p)
    hmax = math.log2(len(probabilities)) if probabilities else 1.0
    return h / hmax if hmax > 0 else 0.0


# ---------------------------------------------------------------------------
# Rolling statistical memory
# ---------------------------------------------------------------------------

class RollingMemory:
    """
    Lightweight temporal memory used by multiple sub-models.
    """

    def __init__(self, maxlen: int = 512):
        self._frames: Deque[SignalSnapshot] = deque(maxlen=maxlen)

    def push(self, frame: SignalSnapshot) -> None:
        self._frames.append(frame)

    def __len__(self) -> int:
        return len(self._frames)

    def last(self) -> Optional[SignalSnapshot]:
        return self._frames[-1] if self._frames else None

    def values(self, attr: str, n: Optional[int] = None) -> List[float]:
        frames = list(self._frames)[-n:] if n else list(self._frames)
        out: List[float] = []
        for f in frames:
            val = getattr(f, attr, None)
            if isinstance(val, (int, float)):
                out.append(float(val))
        return out

    def trend(self, attr: str, n: int = 30) -> float:
        vals = self.values(attr, n=n)
        if len(vals) < 3:
            return 0.0
        # simple linear trend via centered finite difference
        head = safe_mean(vals[: len(vals) // 2], default=vals[0])
        tail = safe_mean(vals[len(vals) // 2 :], default=vals[-1])
        return tail - head

    def zscore_latest(self, attr: str, n: int = 80) -> float:
        vals = self.values(attr, n=n)
        if len(vals) < 10:
            return 0.0
        mu = safe_mean(vals)
        sd = safe_std(vals, default=1e-6)
        if sd < 1e-6:
            return 0.0
        x = vals[-1]
        return (x - mu) / sd


# ---------------------------------------------------------------------------
# Causal graph and inference
# ---------------------------------------------------------------------------

class CausalGraph:
    """
    Minimal weighted causal graph with intervention simulation.
    """

    def __init__(self):
        self.nodes: Dict[str, float] = {}
        self.edges: Dict[Tuple[str, str], float] = {}

    def set_node(self, name: str, value: float) -> None:
        self.nodes[name] = clamp(value, 0.0, 1.0)

    def add_edge(self, src: str, dst: str, weight: float) -> None:
        self.edges[(src, dst)] = float(weight)

    def propagate(self, iterations: int = 2) -> Dict[str, float]:
        state = dict(self.nodes)
        for _ in range(max(1, iterations)):
            nxt = dict(state)
            for (src, dst), w in self.edges.items():
                if src not in state or dst not in state:
                    continue
                influence = state[src] * w
                nxt[dst] = clamp(nxt[dst] + influence * 0.25, 0.0, 1.0)
            state = nxt
        return state

    def intervene(self, assignments: Dict[str, float], iterations: int = 2) -> Dict[str, float]:
        original = dict(self.nodes)
        for k, v in assignments.items():
            if k in self.nodes:
                self.nodes[k] = clamp(v, 0.0, 1.0)
        out = self.propagate(iterations=iterations)
        self.nodes = original
        return out


class CausalReasoner:
    """
    Builds causal hypotheses and computes their confidence.
    """

    def __init__(self):
        self.graph = CausalGraph()
        self._build_template()

    def _build_template(self) -> None:
        # core latent nodes
        for n in [
            "sensor_instability",
            "control_path_degradation",
            "systemic_spread",
            "physical_hazard",
            "operator_overload",
            "mitigation_delay",
            "impact_escalation",
        ]:
            self.graph.set_node(n, 0.1)

        # causal links
        self.graph.add_edge("sensor_instability", "control_path_degradation", 0.75)
        self.graph.add_edge("control_path_degradation", "mitigation_delay", 0.65)
        self.graph.add_edge("systemic_spread", "operator_overload", 0.85)
        self.graph.add_edge("operator_overload", "mitigation_delay", 0.55)
        self.graph.add_edge("mitigation_delay", "impact_escalation", 0.8)
        self.graph.add_edge("physical_hazard", "impact_escalation", 0.9)
        self.graph.add_edge("sensor_instability", "physical_hazard", 0.4)
        self.graph.add_edge("systemic_spread", "impact_escalation", 0.5)

    def _seed_from_snapshot(self, s: SignalSnapshot) -> None:
        self.graph.set_node("sensor_instability", clamp(0.5 * s.score_std + 0.5 * s.uncertainty, 0.0, 1.0))
        self.graph.set_node("control_path_degradation", clamp(0.65 * s.drift_probability + 0.2 * s.uncertainty, 0.0, 1.0))
        self.graph.set_node("systemic_spread", clamp(s.spread_ratio, 0.0, 1.0))
        self.graph.set_node("physical_hazard", clamp(s.max_score, 0.0, 1.0))
        self.graph.set_node("operator_overload", clamp(0.8 * s.spread_ratio + 0.2 * s.flagged_count / max(1, s.total_nodes), 0.0, 1.0))
        self.graph.set_node("mitigation_delay", clamp(0.45 * s.drift_probability + 0.25 * s.uncertainty, 0.0, 1.0))
        self.graph.set_node("impact_escalation", clamp(0.7 * s.mean_score + 0.3 * s.impact_bias_ratio, 0.0, 1.0))

    def infer(self, s: SignalSnapshot) -> List[CausalHypothesis]:
        self._seed_from_snapshot(s)
        posterior = self.graph.propagate(iterations=3)

        # Counterfactual probes
        cf_reduce_spread = self.graph.intervene({"systemic_spread": 0.1}, iterations=3)
        cf_reduce_hazard = self.graph.intervene({"physical_hazard": 0.1}, iterations=3)
        cf_reduce_delay = self.graph.intervene({"mitigation_delay": 0.1}, iterations=3)

        base = posterior.get("impact_escalation", 0.5)
        gain_spread = clamp(base - cf_reduce_spread.get("impact_escalation", base), 0.0, 1.0)
        gain_hazard = clamp(base - cf_reduce_hazard.get("impact_escalation", base), 0.0, 1.0)
        gain_delay = clamp(base - cf_reduce_delay.get("impact_escalation", base), 0.0, 1.0)

        hypotheses = [
            CausalHypothesis(
                name="SystemicSpreadDominant",
                likelihood=posterior.get("systemic_spread", 0.0),
                affected_scope=clamp(s.spread_ratio, 0.0, 1.0),
                controllability=clamp(1.0 - posterior.get("mitigation_delay", 0.0), 0.0, 1.0),
                confidence=clamp(gain_spread * 1.2, 0.0, 1.0),
                narrative="Cross-zone spread is likely the primary escalation driver.",
            ),
            CausalHypothesis(
                name="PhysicalHazardDominant",
                likelihood=posterior.get("physical_hazard", 0.0),
                affected_scope=clamp(s.max_score, 0.0, 1.0),
                controllability=clamp(0.9 - 0.4 * posterior.get("physical_hazard", 0.0), 0.0, 1.0),
                confidence=clamp(gain_hazard * 1.2, 0.0, 1.0),
                narrative="Local physical anomaly intensity dominates short-term risk.",
            ),
            CausalHypothesis(
                name="MitigationLatencyDominant",
                likelihood=posterior.get("mitigation_delay", 0.0),
                affected_scope=clamp(0.7 * s.drift_probability + 0.3 * s.uncertainty, 0.0, 1.0),
                controllability=clamp(0.8 - 0.6 * s.uncertainty, 0.0, 1.0),
                confidence=clamp(gain_delay * 1.2, 0.0, 1.0),
                narrative="Decision latency and ambiguity are amplifying risk propagation.",
            ),
        ]
        return sorted(hypotheses, key=lambda h: h.confidence * h.likelihood, reverse=True)


# ---------------------------------------------------------------------------
# Bayesian evidence aggregator
# ---------------------------------------------------------------------------

class BayesianEvidence:
    """
    Bayesian-like aggregator over hand-crafted evidence channels.
    """

    def __init__(self):
        self.alpha: Dict[str, float] = defaultdict(lambda: 1.0)
        self.beta: Dict[str, float] = defaultdict(lambda: 1.0)

    def update(self, key: str, success_signal: float) -> None:
        s = clamp(success_signal, 0.0, 1.0)
        self.alpha[key] += s
        self.beta[key] += (1.0 - s)

    def mean(self, key: str) -> float:
        a = self.alpha[key]
        b = self.beta[key]
        return a / (a + b)

    def confidence(self, key: str) -> float:
        a = self.alpha[key]
        b = self.beta[key]
        var = (a * b) / (((a + b) ** 2) * (a + b + 1.0))
        # map low variance to high confidence
        return clamp(1.0 - 12.0 * var, 0.0, 1.0)


class EvidenceFusion:
    """
    Combines statistical and causal signals into compact factors.
    """

    def __init__(self):
        self.bayes = BayesianEvidence()

    def fuse(self, s: SignalSnapshot, hypotheses: List[CausalHypothesis]) -> Dict[str, float]:
        top = hypotheses[0] if hypotheses else None
        top_conf = top.confidence if top else 0.3
        top_like = top.likelihood if top else 0.3
        uncertainty = clamp(s.uncertainty, 0.0, 1.0)
        entropy = clamp(s.severity_entropy, 0.0, 1.0)

        self.bayes.update("drift_control", 1.0 - s.drift_probability)
        self.bayes.update("entropy_health", entropy)
        self.bayes.update("spread_control", 1.0 - s.spread_ratio)
        self.bayes.update("confidence_health", 1.0 - uncertainty)

        factors = {
            "risk_intensity": clamp(0.5 * s.max_score + 0.3 * s.mean_score + 0.2 * s.spread_ratio, 0.0, 1.0),
            "causal_certainty": clamp(0.55 * top_conf + 0.45 * top_like, 0.0, 1.0),
            "operability": clamp(
                0.4 * self.bayes.mean("drift_control")
                + 0.3 * self.bayes.mean("spread_control")
                + 0.3 * self.bayes.mean("confidence_health"),
                0.0,
                1.0,
            ),
            "diversity_health": clamp(self.bayes.mean("entropy_health"), 0.0, 1.0),
            "posterior_confidence": clamp(
                safe_mean([
                    self.bayes.confidence("drift_control"),
                    self.bayes.confidence("entropy_health"),
                    self.bayes.confidence("spread_control"),
                    self.bayes.confidence("confidence_health"),
                ], default=0.4),
                0.0,
                1.0,
            ),
        }
        return factors


# ---------------------------------------------------------------------------
# Risk physics model
# ---------------------------------------------------------------------------

class RiskPhysics:
    """
    Uses control-inspired energy notions to characterize escalation dynamics.
    """

    def __init__(self):
        self.energy_history: Deque[float] = deque(maxlen=200)

    def energy(self, s: SignalSnapshot) -> float:
        # pseudo-Lyapunov energy
        e = (
            0.45 * (s.mean_score ** 2)
            + 0.35 * (s.spread_ratio ** 2)
            + 0.20 * (s.uncertainty ** 2)
        )
        return clamp(e, 0.0, 1.0)

    def gradient(self, current: float) -> float:
        self.energy_history.append(current)
        if len(self.energy_history) < 4:
            return 0.0
        vals = list(self.energy_history)
        recent = safe_mean(vals[-3:], default=vals[-1])
        prev = safe_mean(vals[-6:-3], default=vals[-4])
        return recent - prev

    def characterize(self, s: SignalSnapshot) -> Dict[str, float]:
        e = self.energy(s)
        g = self.gradient(e)
        turbulence = clamp(0.6 * abs(g) + 0.4 * s.score_std, 0.0, 1.0)
        stability = clamp(1.0 - (0.7 * e + 0.3 * turbulence), 0.0, 1.0)
        return {
            "energy": e,
            "energy_gradient": g,
            "turbulence": turbulence,
            "stability": stability,
        }


# ---------------------------------------------------------------------------
# Multi-objective policy simulator
# ---------------------------------------------------------------------------

@dataclass
class PolicyContext:
    risk_intensity: float
    causal_certainty: float
    operability: float
    diversity_health: float
    posterior_confidence: float
    energy: float
    energy_gradient: float
    turbulence: float
    stability: float


class PolicySimulator:
    """
    Monte-Carlo policy evaluation with multiple objectives.
    """

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
        self.exploration_noise = 0.03

    def _sample_noise(self) -> float:
        return self.rng.uniform(-self.exploration_noise, self.exploration_noise)

    def _loss_model(self, strategy: str, c: PolicyContext) -> float:
        # lower is better
        if strategy == STRATEGY_CONTAINMENT:
            base = (
                0.55 * c.risk_intensity
                + 0.25 * max(0.0, c.energy_gradient)
                + 0.20 * c.turbulence
            )
            overhead = 0.25 * (1.0 - c.operability)
            return clamp(base + overhead + self._sample_noise(), 0.0, 1.0)
        if strategy == STRATEGY_MAINTENANCE:
            base = (
                0.45 * c.risk_intensity
                + 0.20 * c.energy
                + 0.20 * (1.0 - c.diversity_health)
                + 0.15 * (1.0 - c.causal_certainty)
            )
            return clamp(base + self._sample_noise(), 0.0, 1.0)
        if strategy == STRATEGY_OBSERVE:
            penalty = 0.55 * c.risk_intensity + 0.25 * max(0.0, c.energy_gradient)
            benefit = 0.35 * (1.0 - c.causal_certainty) + 0.25 * (1.0 - c.posterior_confidence)
            return clamp(penalty - benefit + 0.2 + self._sample_noise(), 0.0, 1.0)
        # nominal
        residual = 0.35 * c.risk_intensity + 0.20 * max(0.0, c.energy_gradient)
        return clamp(residual + 0.1 + self._sample_noise(), 0.0, 1.0)

    def _recovery_model(self, strategy: str, c: PolicyContext) -> float:
        # higher is better
        if strategy == STRATEGY_CONTAINMENT:
            gain = (
                0.50 * c.causal_certainty
                + 0.30 * c.operability
                + 0.20 * (1.0 - c.risk_intensity)
            )
            return clamp(gain + self._sample_noise(), 0.0, 1.0)
        if strategy == STRATEGY_MAINTENANCE:
            gain = (
                0.40 * c.operability
                + 0.35 * c.diversity_health
                + 0.25 * c.stability
            )
            return clamp(gain + self._sample_noise(), 0.0, 1.0)
        if strategy == STRATEGY_OBSERVE:
            gain = (
                0.35 * (1.0 - c.risk_intensity)
                + 0.35 * (1.0 - c.causal_certainty)
                + 0.30 * c.posterior_confidence
            )
            return clamp(gain + self._sample_noise(), 0.0, 1.0)
        gain = 0.50 * c.stability + 0.30 * c.operability + 0.20 * c.diversity_health
        return clamp(gain + self._sample_noise(), 0.0, 1.0)

    def evaluate(self, strategy: str, c: PolicyContext, trials: int = 80) -> PolicyScore:
        losses: List[float] = []
        recov: List[float] = []
        for _ in range(max(10, trials)):
            losses.append(self._loss_model(strategy, c))
            recov.append(self._recovery_model(strategy, c))

        expected_loss = safe_mean(losses, default=0.5)
        expected_recovery = safe_mean(recov, default=0.5)
        confidence = clamp(1.0 - safe_std(losses + recov, default=0.25), 0.0, 1.0)

        # utility combines recovery, confidence, and penalty for loss
        utility = clamp(
            0.52 * expected_recovery
            + 0.28 * confidence
            - 0.45 * expected_loss
            + 0.10,
            0.0,
            1.0,
        )
        return PolicyScore(
            strategy=strategy,
            utility=utility,
            expected_loss=expected_loss,
            expected_recovery=expected_recovery,
            confidence=confidence,
            diagnostics={
                "loss_p90": percentile(losses, 0.9, default=expected_loss),
                "loss_p50": percentile(losses, 0.5, default=expected_loss),
                "recovery_p50": percentile(recov, 0.5, default=expected_recovery),
            },
        )


# ---------------------------------------------------------------------------
# Contextual bandit for strategic adaptation
# ---------------------------------------------------------------------------

class ContextualBandit:
    """
    A simple UCB-style bandit with strategy memory.
    """

    def __init__(self):
        self.counts: Dict[str, int] = defaultdict(int)
        self.value: Dict[str, float] = defaultdict(float)
        self.total_steps: int = 0

    def score(self, strategy: str) -> float:
        n = self.counts[strategy]
        v = self.value[strategy]
        if n == 0:
            return 1.0  # optimistic init
        bonus = math.sqrt(2.0 * math.log(max(1, self.total_steps + 1)) / n)
        return v + bonus

    def choose(self, candidates: List[PolicyScore]) -> PolicyScore:
        self.total_steps += 1
        augmented = []
        for c in candidates:
            bandit_bonus = self.score(c.strategy)
            augmented.append((c.utility + 0.15 * bandit_bonus, c))
        augmented.sort(key=lambda x: x[0], reverse=True)
        return augmented[0][1]

    def update(self, strategy: str, reward: float) -> None:
        self.counts[strategy] += 1
        n = self.counts[strategy]
        prev = self.value[strategy]
        self.value[strategy] = prev + (reward - prev) / n


# ---------------------------------------------------------------------------
# Meta-critic and auditability
# ---------------------------------------------------------------------------

class MetaCritic:
    """
    Audits decision quality and proposes confidence attenuation if needed.
    """

    def __init__(self):
        self.recent_decisions: Deque[AGIPivotDecision] = deque(maxlen=128)

    def assess(self, decision: AGIPivotDecision) -> Tuple[float, str]:
        # Detect overconfidence during high-uncertainty contexts
        conf = decision.confidence
        unc = decision.uncertainty
        risk = decision.risk
        attenuation = 1.0
        notes: List[str] = []

        if unc > 0.55 and conf > 0.75:
            attenuation *= 0.85
            notes.append("confidence attenuated due to high uncertainty")
        if risk > 0.85 and decision.strategy == STRATEGY_NOMINAL:
            attenuation *= 0.75
            notes.append("nominal strategy penalized under extreme risk")
        if decision.strategy == STRATEGY_OBSERVE and risk > 0.75:
            attenuation *= 0.85
            notes.append("observe strategy penalized under elevated risk")

        summary = "; ".join(notes) if notes else "meta-check passed"
        return attenuation, summary

    def record(self, d: AGIPivotDecision) -> None:
        self.recent_decisions.append(d)

    def confidence_baseline(self) -> float:
        if not self.recent_decisions:
            return 0.6
        return safe_mean([d.confidence for d in self.recent_decisions], default=0.6)


# ---------------------------------------------------------------------------
# Main AGI strategy core
# ---------------------------------------------------------------------------

class AGIStrategyCore:
    """
    End-to-end decision core:
      signals -> causal inference -> evidence fusion -> risk physics
      -> multi-policy simulation -> contextual bandit -> meta-critique
    """

    def __init__(self, seed: int = 42):
        self.memory = RollingMemory(maxlen=1024)
        self.causal = CausalReasoner()
        self.fusion = EvidenceFusion()
        self.physics = RiskPhysics()
        self.sim = PolicySimulator(seed=seed)
        self.bandit = ContextualBandit()
        self.critic = MetaCritic()
        self.rng = random.Random(seed + 17)
        self._last_reward_time = time.time()

    # ------------------------ input normalization -------------------------

    def _build_snapshot(
        self,
        anomaly_scores: Sequence[float],
        flagged_count: int,
        total_nodes: int,
        external: Optional[Dict[str, Any]] = None,
    ) -> SignalSnapshot:
        external = external or {}
        scores = [float(clamp(s, 0.0, 1.0)) for s in anomaly_scores] or [0.0]
        mean_score = safe_mean(scores, default=0.0)
        max_score = max(scores) if scores else 0.0
        std = safe_std(scores, default=0.0)
        spread_ratio = clamp(flagged_count / max(1, total_nodes), 0.0, 1.0)

        # optional telemetry hints from caller
        drift_probability = float(clamp(external.get("drift_probability", 0.0), 0.0, 1.0))
        uncertainty = float(clamp(external.get("uncertainty", 0.0), 0.0, 1.0))
        impact_bias_ratio = float(clamp(external.get("impact_bias_ratio", 0.0), 0.0, 1.0))
        severity_entropy = float(clamp(external.get("severity_entropy", 0.75), 0.0, 1.0))

        # fallback heuristics if caller did not provide values
        if "drift_probability" not in external:
            drift_probability = clamp(
                0.35 * max(0.0, self.memory.trend("mean_score", n=40))
                + 0.25 * max(0.0, self.memory.trend("spread_ratio", n=40))
                + 0.40 * clamp(abs(self.memory.zscore_latest("mean_score", n=80)) / 3.0, 0.0, 1.0),
                0.0,
                1.0,
            )
        if "uncertainty" not in external:
            uncertainty = clamp(0.55 * std + 0.45 * (1.0 - severity_entropy), 0.0, 1.0)
        if "impact_bias_ratio" not in external:
            high = sum(1 for s in scores if s >= 0.9)
            impact_bias_ratio = high / max(1, len(scores))
        if "severity_entropy" not in external:
            bins = [0, 0, 0, 0]
            for sc in scores:
                if sc >= 0.8:
                    bins[0] += 1
                elif sc >= 0.6:
                    bins[1] += 1
                elif sc >= 0.4:
                    bins[2] += 1
                else:
                    bins[3] += 1
            probs = [b / max(1, len(scores)) for b in bins]
            severity_entropy = normalized_entropy(probs)

        return SignalSnapshot(
            timestamp=time.time(),
            flagged_count=flagged_count,
            total_nodes=total_nodes,
            max_score=max_score,
            mean_score=mean_score,
            score_std=std,
            spread_ratio=spread_ratio,
            severity_entropy=severity_entropy,
            drift_probability=drift_probability,
            uncertainty=uncertainty,
            impact_bias_ratio=impact_bias_ratio,
            context=dict(external),
        )

    # ------------------------ decision internals --------------------------

    def _hard_guardrails(self, s: SignalSnapshot) -> Optional[AGIPivotDecision]:
        if s.flagged_count <= 0:
            return AGIPivotDecision(
                strategy=STRATEGY_NOMINAL,
                reason="No anomalies above threshold.",
                confidence=0.92,
                utility=0.72,
                risk=0.05,
                uncertainty=0.05,
                hypotheses=[],
                policy_scores=[],
                meta={"guardrail": "nominal-no-flagged"},
            )

        if s.max_score >= 0.98 and s.spread_ratio >= 0.20:
            # immediate containment guardrail
            return AGIPivotDecision(
                strategy=STRATEGY_CONTAINMENT,
                reason=(
                    f"Critical joint trigger: max_score={s.max_score:.2f}, "
                    f"spread={s.spread_ratio:.1%}. Guardrail forced containment."
                ),
                confidence=0.95,
                utility=0.88,
                risk=clamp(0.80 + 0.2 * s.max_score, 0.0, 1.0),
                uncertainty=clamp(0.20 + 0.4 * s.uncertainty, 0.0, 1.0),
                hypotheses=[],
                policy_scores=[],
                meta={"guardrail": "critical-spread"},
            )
        return None

    def _to_policy_context(self, fused: Dict[str, float], dyn: Dict[str, float]) -> PolicyContext:
        return PolicyContext(
            risk_intensity=fused["risk_intensity"],
            causal_certainty=fused["causal_certainty"],
            operability=fused["operability"],
            diversity_health=fused["diversity_health"],
            posterior_confidence=fused["posterior_confidence"],
            energy=dyn["energy"],
            energy_gradient=dyn["energy_gradient"],
            turbulence=dyn["turbulence"],
            stability=dyn["stability"],
        )

    def _compose_reason(
        self,
        strategy: str,
        s: SignalSnapshot,
        top_h: Optional[CausalHypothesis],
        policy: Optional[PolicyScore],
    ) -> str:
        if strategy == STRATEGY_CONTAINMENT:
            return (
                f"Containment selected due to high escalation pressure "
                f"(max={s.max_score:.2f}, spread={s.spread_ratio:.1%}, drift={s.drift_probability:.2f}). "
                f"Top hypothesis: {top_h.name if top_h else 'N/A'}."
            )
        if strategy == STRATEGY_MAINTENANCE:
            return (
                f"Maintenance-first selected for actionable but tractable anomalies "
                f"(mean={s.mean_score:.2f}, uncertainty={s.uncertainty:.2f}). "
                f"Top hypothesis: {top_h.name if top_h else 'N/A'}."
            )
        if strategy == STRATEGY_OBSERVE:
            return (
                f"Observe-and-enrich selected because uncertainty dominates confidence "
                f"(uncertainty={s.uncertainty:.2f}, entropy={s.severity_entropy:.2f}). "
                f"Top hypothesis: {top_h.name if top_h else 'N/A'}."
            )
        return "Nominal monitor retained after low aggregate risk assessment."

    # ------------------------ public API ----------------------------------

    def decide(
        self,
        anomaly_scores: Sequence[float],
        flagged_count: int,
        total_nodes: int,
        external: Optional[Dict[str, Any]] = None,
    ) -> AGIPivotDecision:
        snapshot = self._build_snapshot(
            anomaly_scores=anomaly_scores,
            flagged_count=flagged_count,
            total_nodes=total_nodes,
            external=external,
        )
        self.memory.push(snapshot)

        guard = self._hard_guardrails(snapshot)
        if guard is not None:
            self.critic.record(guard)
            return guard

        hypotheses = self.causal.infer(snapshot)
        fused = self.fusion.fuse(snapshot, hypotheses)
        dyn = self.physics.characterize(snapshot)
        context = self._to_policy_context(fused, dyn)

        # evaluate all strategies
        policy_scores = [self.sim.evaluate(st, context, trials=90) for st in ALL_STRATEGIES]
        policy_scores.sort(key=lambda p: p.utility, reverse=True)

        # choose with contextual bandit
        chosen = self.bandit.choose(policy_scores)
        top_h = hypotheses[0] if hypotheses else None

        risk = clamp(
            0.45 * fused["risk_intensity"]
            + 0.25 * dyn["energy"]
            + 0.20 * max(0.0, dyn["energy_gradient"])
            + 0.10 * snapshot.drift_probability,
            0.0,
            1.0,
        )

        confidence = clamp(
            0.35 * chosen.confidence
            + 0.30 * fused["posterior_confidence"]
            + 0.20 * fused["causal_certainty"]
            + 0.15 * (1.0 - snapshot.uncertainty),
            0.0,
            1.0,
        )

        decision = AGIPivotDecision(
            strategy=chosen.strategy,
            reason=self._compose_reason(chosen.strategy, snapshot, top_h, chosen),
            confidence=confidence,
            utility=chosen.utility,
            risk=risk,
            uncertainty=snapshot.uncertainty,
            hypotheses=hypotheses,
            policy_scores=policy_scores,
            meta={
                "snapshot": {
                    "flagged_count": snapshot.flagged_count,
                    "total_nodes": snapshot.total_nodes,
                    "max_score": snapshot.max_score,
                    "mean_score": snapshot.mean_score,
                    "spread_ratio": snapshot.spread_ratio,
                    "severity_entropy": snapshot.severity_entropy,
                    "drift_probability": snapshot.drift_probability,
                },
                "fused": fused,
                "dynamics": dyn,
                "chosen_policy": {
                    "utility": chosen.utility,
                    "expected_loss": chosen.expected_loss,
                    "expected_recovery": chosen.expected_recovery,
                },
            },
        )

        attenuation, meta_note = self.critic.assess(decision)
        if attenuation < 1.0:
            decision.confidence = clamp(decision.confidence * attenuation, 0.0, 1.0)
            decision.meta["meta_critic"] = meta_note
        else:
            decision.meta["meta_critic"] = "meta-check passed"

        # bandit pseudo-reward update
        reward = clamp(
            0.50 * decision.utility
            + 0.30 * (1.0 - decision.risk)
            + 0.20 * decision.confidence,
            0.0,
            1.0,
        )
        self.bandit.update(decision.strategy, reward)
        self.critic.record(decision)
        return decision

    def explain_short(self, decision: AGIPivotDecision) -> str:
        """
        Compact explanation string for logs/UI headers.
        """
        return (
            f"{decision.strategy} | conf={decision.confidence:.2f} "
            f"risk={decision.risk:.2f} util={decision.utility:.2f} | {decision.reason}"
        )

    def health_report(self) -> Dict[str, Any]:
        """
        Returns internal health and adaptation diagnostics.
        """
        return {
            "memory_size": len(self.memory),
            "bandit_total_steps": self.bandit.total_steps,
            "bandit_counts": dict(self.bandit.counts),
            "bandit_values": {k: round(v, 4) for k, v in self.bandit.value.items()},
            "confidence_baseline": round(self.critic.confidence_baseline(), 4),
            "trend_mean_score": round(self.memory.trend("mean_score", n=50), 4),
            "trend_spread_ratio": round(self.memory.trend("spread_ratio", n=50), 4),
            "zscore_mean_score": round(self.memory.zscore_latest("mean_score", n=80), 4),
        }


# ---------------------------------------------------------------------------
# Public singleton + convenience adapter
# ---------------------------------------------------------------------------

_AGI_CORE = AGIStrategyCore(seed=42)


def make_agi_pivot_decision(
    anomaly_scores: Sequence[float],
    flagged_count: int,
    total_nodes: int,
    external: Optional[Dict[str, Any]] = None,
) -> AGIPivotDecision:
    """
    Public function used by orchestration layers.
    """
    return _AGI_CORE.decide(
        anomaly_scores=anomaly_scores,
        flagged_count=flagged_count,
        total_nodes=total_nodes,
        external=external,
    )


def get_agi_core_health() -> Dict[str, Any]:
    return _AGI_CORE.health_report()


# ---------------------------------------------------------------------------
# Self-check (manual)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    rng = random.Random(7)
    for step in range(60):
        total = 20
        scores = [clamp(rng.gauss(0.45, 0.22), 0.0, 1.0) for _ in range(total)]
        if step % 9 == 0:
            # periodic stress pulses
            for i in range(4):
                scores[i] = clamp(scores[i] + 0.35, 0.0, 1.0)
        flagged = sum(1 for s in scores if s >= 0.45)
        decision = make_agi_pivot_decision(
            anomaly_scores=scores,
            flagged_count=flagged,
            total_nodes=total,
            external={
                "severity_entropy": clamp(rng.uniform(0.45, 0.95), 0.0, 1.0),
                "impact_bias_ratio": sum(1 for s in scores if s >= 0.9) / max(1, len(scores)),
            },
        )
        print(f"[{step:02d}] {_AGI_CORE.explain_short(decision)}")
    print("Health:", get_agi_core_health())

