"""
Severity Analysis Module — classifies detected attacks into severity levels
(Low, Medium, High, Critical) using rule-based statistical methods or LLM API.

This module provides a clean public interface for severity classification,
delegating to the GenAI module for LLM-powered analysis and providing
standalone rule-based methods as fallback.

Usage:
    from backend.severity import classify_severity, SeverityLevel

    result = classify_severity(feature_values, feature_names, confidence)
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Dict, List, Optional

import numpy as np

from backend.genai import SeverityPredictor, SeverityResult, AnalysisResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Severity Levels
# ---------------------------------------------------------------------------

class SeverityLevel(str, Enum):
    """Standardised severity levels for DDoS attack classification."""
    CRITICAL = "Critical"
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"

    @classmethod
    def from_string(cls, value: str) -> "SeverityLevel":
        for member in cls:
            if member.value.lower() == value.strip().lower():
                return member
        return cls.MEDIUM


# ---------------------------------------------------------------------------
# Thresholds (configurable)
# ---------------------------------------------------------------------------

@dataclass
class SeverityThresholds:
    """Thresholds used by the rule-based classifier."""
    critical_risk: float = 0.80
    critical_z_mean: float = 3.0
    critical_confidence: float = 0.90
    high_risk: float = 0.60
    high_z_mean: float = 2.0
    medium_risk: float = 0.35
    medium_z_mean: float = 1.0


DEFAULT_THRESHOLDS = SeverityThresholds()


# ---------------------------------------------------------------------------
# Statistical severity classifier (no LLM required)
# ---------------------------------------------------------------------------

@dataclass
class StatisticalSeverity:
    """Result from the statistical rule-based classifier."""
    severity: str
    risk_score: float
    mean_deviation: float
    max_deviation: float
    attack_type: str
    explanation: str
    mitigation: str
    top_features: List[Dict[str, Any]]


def classify_severity_statistical(
    feature_values: np.ndarray,
    feature_names: List[str],
    confidence: float = 1.0,
    thresholds: SeverityThresholds = DEFAULT_THRESHOLDS,
) -> StatisticalSeverity:
    """
    Classify attack severity using z-score deviation analysis.

    The severity is determined by combining ensemble confidence with
    the mean absolute z-score across features:
        risk = 0.5 * min(1, mean_|z| / 4) + 0.5 * confidence

    Parameters
    ----------
    feature_values : Scaled feature vector (z-scored).
    feature_names  : Ordered feature names matching feature_values.
    confidence     : Ensemble model confidence (0-1).
    thresholds     : Configurable severity thresholds.

    Returns
    -------
    StatisticalSeverity with severity level and supporting data.
    """
    abs_vals = np.abs(feature_values)
    mean_abs = float(np.mean(abs_vals))
    max_abs = float(np.max(abs_vals))
    anomaly = min(1.0, mean_abs / 4.0)
    risk = 0.5 * anomaly + 0.5 * confidence

    # Identify top anomalous features
    pairs = sorted(
        zip(feature_names, feature_values.tolist()),
        key=lambda p: abs(p[1]),
        reverse=True,
    )
    top_features = [
        {"name": n, "z_score": round(v, 4), "abs_z": round(abs(v), 4)}
        for n, v in pairs[:10]
    ]

    # Guess attack type from feature heuristics
    attack_type = _guess_attack_type(feature_names, feature_values)

    # Classification
    if risk >= thresholds.critical_risk or (
        mean_abs > thresholds.critical_z_mean and confidence > thresholds.critical_confidence
    ):
        severity = SeverityLevel.CRITICAL.value
        explanation = (
            f"Extreme feature deviation (mean |z|={mean_abs:.2f}, "
            f"max |z|={max_abs:.2f}) with {confidence:.1%} confidence. "
            f"Immediate action required."
        )
        mitigation = (
            "Activate DDoS scrubbing / blackhole routing immediately. "
            "Engage ISP upstream filtering."
        )
    elif risk >= thresholds.high_risk or mean_abs > thresholds.high_z_mean:
        severity = SeverityLevel.HIGH.value
        explanation = (
            f"Significant deviation (mean |z|={mean_abs:.2f}) suggests "
            f"active attack with noticeable service degradation."
        )
        mitigation = (
            "Enable rate-limiting on affected ports and escalate to NOC. "
            "Prepare to failover affected services."
        )
    elif risk >= thresholds.medium_risk or mean_abs > thresholds.medium_z_mean:
        severity = SeverityLevel.MEDIUM.value
        explanation = (
            f"Moderate deviation (mean |z|={mean_abs:.2f}). Likely "
            f"low-to-moderate intensity attack."
        )
        mitigation = "Monitor traffic closely; prepare mitigation rules."
    else:
        severity = SeverityLevel.LOW.value
        explanation = (
            f"Minor deviation (mean |z|={mean_abs:.2f}). Possible "
            f"reconnaissance or very low-rate attack."
        )
        mitigation = "Log the event for trend analysis."

    return StatisticalSeverity(
        severity=severity,
        risk_score=round(risk, 4),
        mean_deviation=round(mean_abs, 4),
        max_deviation=round(max_abs, 4),
        attack_type=attack_type,
        explanation=explanation,
        mitigation=mitigation,
        top_features=top_features,
    )


def _guess_attack_type(names: List[str], vals: np.ndarray) -> str:
    """Heuristic attack type classification based on feature patterns."""
    lnames = [n.lower() for n in names]
    d = dict(zip(lnames, vals))

    scores = {
        "SYN Flood": sum(
            abs(d.get(k, 0))
            for k in ["syn flag count", "syn flag number"]
            if k in d
        ),
        "UDP Flood": sum(
            abs(d.get(k, 0))
            for k in ["protocol", "fwd header length"]
            if k in d
        ),
        "HTTP Flood": sum(
            abs(d.get(k, 0))
            for k in ["fwd seg size min", "subflow fwd bytes"]
            if k in d
        ),
        "ICMP Flood": abs(d.get("protocol", 0)) if d.get("protocol", 0) < -1 else 0,
        "DNS Amplification": sum(
            abs(d.get(k, 0))
            for k in ["bwd packets length total", "avg bwd segment size"]
            if k in d
        ),
        "NTP Amplification": sum(
            abs(d.get(k, 0))
            for k in ["bwd packet length max", "avg packet size"]
            if k in d
        ),
    }
    best = max(scores, key=scores.get)
    return best if scores[best] >= 0.5 else "Generic DDoS"


# ---------------------------------------------------------------------------
# Unified classify function
# ---------------------------------------------------------------------------

def classify_severity(
    feature_values: np.ndarray,
    feature_names: List[str],
    confidence: float = 1.0,
    model_name: str = "Ensemble",
    severity_predictor: Optional[SeverityPredictor] = None,
) -> SeverityResult:
    """
    Classify attack severity using LLM if available, otherwise rule-based.

    Parameters
    ----------
    feature_values     : Scaled feature array (1-D).
    feature_names      : Feature names.
    confidence         : Ensemble confidence.
    model_name         : Name of the model that triggered detection.
    severity_predictor : Optional SeverityPredictor instance (GenAI).

    Returns
    -------
    SeverityResult from genai module.
    """
    if severity_predictor is not None:
        return severity_predictor.predict(
            feature_values, feature_names, confidence, model_name
        )

    # Pure rule-based fallback
    stat = classify_severity_statistical(feature_values, feature_names, confidence)
    return SeverityResult(
        severity=stat.severity,
        attack_type=stat.attack_type,
        explanation=stat.explanation,
        mitigation=stat.mitigation,
        risk_score=stat.risk_score,
        source="rule_based",
        raw_response="",
    )


# ---------------------------------------------------------------------------
# Batch severity classification
# ---------------------------------------------------------------------------

def classify_batch(
    feature_matrix: np.ndarray,
    feature_names: List[str],
    confidences: Optional[np.ndarray] = None,
    severity_predictor: Optional[SeverityPredictor] = None,
) -> List[SeverityResult]:
    """Classify severity for a batch of samples."""
    n = len(feature_matrix)
    if confidences is None:
        confidences = np.ones(n)
    return [
        classify_severity(
            feature_matrix[i], feature_names, confidences[i],
            severity_predictor=severity_predictor,
        )
        for i in range(n)
    ]


# ---------------------------------------------------------------------------
# Mitigation recommendations database
# ---------------------------------------------------------------------------

MITIGATION_DB: Dict[str, List[str]] = {
    "Critical": [
        "Immediately activate upstream DDoS scrubbing service",
        "Enable blackhole routing for affected IP ranges",
        "Engage ISP for volumetric traffic filtering",
        "Activate incident response team and initiate IR playbook",
        "Consider temporary service failover to backup infrastructure",
    ],
    "High": [
        "Enable aggressive rate-limiting on edge firewalls",
        "Deploy SYN cookies on all public-facing servers",
        "Notify NOC and begin active monitoring",
        "Prepare DDoS scrubbing service for potential activation",
        "Block known malicious source IP ranges",
    ],
    "Medium": [
        "Enable standard rate-limiting rules",
        "Increase monitoring granularity on affected services",
        "Review and update firewall ACLs",
        "Prepare escalation procedures if intensity increases",
    ],
    "Low": [
        "Log event for trend analysis and correlation",
        "Update threat intelligence feeds",
        "Review baseline traffic patterns for anomaly adjustment",
    ],
}


def get_mitigations(severity: str) -> List[str]:
    """Get recommended mitigation actions for a severity level."""
    return MITIGATION_DB.get(severity, MITIGATION_DB["Medium"])
