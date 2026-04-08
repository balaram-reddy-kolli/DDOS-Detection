"""
GenAI severity module — OpenAI / Gemini / rule-based fallback.
Extracted from the notebook's GenAISeverityPredictor for backend use.
"""

import json
import hashlib
import logging
import os
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ── Data classes ─────────────────────────────────────────────────────────────


@dataclass
class SeverityResult:
    severity: str = "Medium"
    attack_type: str = "Unknown"
    explanation: str = ""
    mitigation: str = ""
    risk_score: float = 0.0
    source: str = "genai"
    raw_response: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SecurityReport:
    overall_threat_level: str = "Unknown"
    executive_summary: str = ""
    technical_summary: str = ""
    top_recommendations: List[str] = field(default_factory=list)
    estimated_impact: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AnalysisResult:
    """Deep LLM-powered analysis of a detected attack."""
    attack_profile: str = ""
    attack_vector: str = ""
    mitre_tactics: List[str] = field(default_factory=list)
    mitre_techniques: List[str] = field(default_factory=list)
    traffic_anomalies: List[str] = field(default_factory=list)
    network_impact: str = ""
    estimated_intensity: str = ""
    kill_chain_phase: str = ""
    response_playbook: List[str] = field(default_factory=list)
    ioc_indicators: List[str] = field(default_factory=list)
    historical_context: str = ""
    risk_timeline: str = ""
    confidence_assessment: str = ""
    executive_summary: str = ""
    source: str = "genai"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ── Prompt templates ─────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a senior cybersecurity analyst specializing in DDoS attack "
    "analysis and network intrusion detection. You have deep expertise in "
    "analyzing CIC-DDoS2019 dataset features and classifying DDoS attack "
    "severity. You always respond in valid JSON."
)

SEVERITY_TEMPLATE = """\
Analyze the following network traffic flow flagged as a DDoS attack by our ML \
detection pipeline. Based on the feature values, determine the attack severity \
and provide a brief explanation.

**Detection Model:** {model_name}
**Detection Confidence:** {confidence:.2%}

**Key Network Traffic Features:**
{feature_summary}

Instructions:
1. Classify severity as exactly one of: "Critical", "High", "Medium", or "Low".
2. Identify the most likely attack type.
3. Provide a concise explanation (2-3 sentences).
4. Suggest one specific mitigation action.

Respond ONLY with JSON:
{{"severity": "<Critical|High|Medium|Low>", "attack_type": "<type>", \
"explanation": "<why>", "mitigation": "<action>", "risk_score": <0.0-1.0>}}
"""

DEEP_ANALYSIS_TEMPLATE = """\
You are a senior cybersecurity analyst. A DDoS attack has been detected by our \
multi-model ML pipeline. Perform a comprehensive deep analysis of this attack \
based on the network traffic features provided.

**Detection Summary:**
- Models Used: {models_used}
- Ensemble Confidence: {confidence:.2%}
- Severity Level: {severity}
- Attack Type (initial): {attack_type}

**Per-Model Breakdown:**
{model_breakdown}

**Top Network Traffic Features (z-scored):**
{feature_summary}

Provide a thorough analysis covering ALL of the following aspects:

1. **Attack Profile**: Detailed description of the attack pattern and behavior.
2. **Attack Vector**: How the attack is being carried out (e.g., volumetric, protocol, application layer).
3. **MITRE ATT&CK Mapping**: Relevant tactics and techniques (use official IDs like T1498, T1499).
4. **Traffic Anomalies**: Specific anomalous patterns visible in the feature data.
5. **Network Impact**: Expected impact on network infrastructure and services.
6. **Estimated Intensity**: Rate the intensity (Low/Medium/High/Extreme) with reasoning.
7. **Kill Chain Phase**: Where this attack sits in the cyber kill chain.
8. **Response Playbook**: Step-by-step incident response actions (5-7 concrete steps).
9. **IOC Indicators**: Indicators of compromise to watch for.
10. **Historical Context**: Similar known attacks or campaigns this resembles.
11. **Risk Timeline**: How the threat may evolve if not mitigated.
12. **Confidence Assessment**: How confident you are in this analysis and why.
13. **Executive Summary**: 3-4 sentence summary for non-technical stakeholders.

Respond ONLY with JSON:
{{"attack_profile": "<detailed description>", \
"attack_vector": "<vector type and details>", \
"mitre_tactics": ["<tactic1>", "<tactic2>"], \
"mitre_techniques": ["<T-ID: technique name>", ...], \
"traffic_anomalies": ["<anomaly1>", "<anomaly2>", ...], \
"network_impact": "<impact description>", \
"estimated_intensity": "<Low|Medium|High|Extreme>", \
"kill_chain_phase": "<phase>", \
"response_playbook": ["<step1>", "<step2>", ...], \
"ioc_indicators": ["<ioc1>", "<ioc2>", ...], \
"historical_context": "<context>", \
"risk_timeline": "<timeline>", \
"confidence_assessment": "<assessment>", \
"executive_summary": "<summary>"}}
"""

REPORT_TEMPLATE = """\
Given the following summary of DDoS attacks detected in a network traffic dataset, \
generate a concise security assessment report.

Dataset: CIC-DDoS2019
Total Flows: {total_flows}
Attacks Detected: {attack_count} ({attack_pct:.1%})
Detection Model: {model_name} (F1={f1:.4f}, ROC-AUC={roc_auc:.4f})

Severity Distribution:
{severity_distribution}

Top Feature Statistics (attacks only):
{feature_stats}

Respond ONLY with JSON:
{{"overall_threat_level": "<Critical|High|Medium|Low>", \
"executive_summary": "<2-3 sentences>", "technical_summary": "<3-4 sentences>", \
"top_recommendations": ["<rec1>", "<rec2>", "<rec3>"], \
"estimated_impact": "<impact>"}}
"""


# ── Helpers ──────────────────────────────────────────────────────────────────

def _fmt_features(names, values, top_k=15):
    pairs = sorted(zip(names, values), key=lambda p: abs(p[1]), reverse=True)
    return "\n".join(f"  - {n}: {v:.4f}" for n, v in pairs[:top_k])


# ── Main class ───────────────────────────────────────────────────────────────

class SeverityPredictor:
    LEVELS = ("Critical", "High", "Medium", "Low")

    def __init__(
        self,
        provider: str = "openai",
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 512,
    ):
        self.provider = provider.lower()
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._client = None

        self.api_key = api_key or os.environ.get(
            "OPENAI_API_KEY" if self.provider == "openai" else "GOOGLE_API_KEY", ""
        )
        if model_name:
            self.model_name = model_name
        elif self.provider == "openai":
            self.model_name = "gpt-4o-mini"
        else:
            self.model_name = "gemini-1.5-flash"

        self.cache_enabled = (
            os.environ.get("GENAI_CACHE_ENABLED", "1").strip().lower()
            not in {"0", "false", "no"}
        )
        default_cache_path = Path(__file__).resolve().parent / "cache" / "genai_cache.json"
        self.cache_path = Path(os.environ.get("GENAI_CACHE_PATH", str(default_cache_path)))
        self._cache_lock = threading.RLock()
        self._cache: Dict[str, Dict[str, Dict[str, Any]]] = {
            "severity": {},
            "deep_analysis": {},
        }
        self._load_cache()

    # ── LLM ──────────────────────────────────────────────────

    @property
    def has_api_key(self) -> bool:
        return bool(self.api_key)

    def _get_client(self):
        if self._client is not None:
            return self._client
        if self.provider == "openai":
            from openai import OpenAI
            self._client = OpenAI(api_key=self.api_key)
        else:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            self._client = genai.GenerativeModel(self.model_name)
        return self._client

    def _call_llm(self, user_prompt: str) -> str:
        client = self._get_client()
        if self.provider == "openai":
            resp = client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                response_format={"type": "json_object"},
            )
            return resp.choices[0].message.content
        else:
            resp = client.generate_content(
                SYSTEM_PROMPT + "\n\n" + user_prompt,
                generation_config={
                    "temperature": self.temperature,
                    "max_output_tokens": self.max_tokens,
                    "response_mime_type": "application/json",
                },
            )
            return resp.text

    @staticmethod
    def _parse_json(text: str) -> dict:
        text = text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            s, e = text.find("{"), text.rfind("}") + 1
            if s != -1 and e > s:
                return json.loads(text[s:e])
            raise

    @classmethod
    def _validate_severity(cls, val: str) -> str:
        for lvl in cls.LEVELS:
            if lvl.lower() == val.strip().lower():
                return lvl
        return "Medium"

    # ── Cache helpers ───────────────────────────────────────

    def _load_cache(self) -> None:
        if not self.cache_enabled or not self.cache_path.exists():
            return
        try:
            with open(self.cache_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                severity = data.get("severity", {})
                deep_analysis = data.get("deep_analysis", {})
                self._cache["severity"] = severity if isinstance(severity, dict) else {}
                self._cache["deep_analysis"] = deep_analysis if isinstance(deep_analysis, dict) else {}
        except Exception as exc:
            logger.warning("Could not load GenAI cache from %s: %s", self.cache_path, exc)

    def _persist_cache(self) -> None:
        if not self.cache_enabled:
            return
        try:
            with self._cache_lock:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
                with open(tmp_path, "w", encoding="utf-8") as f:
                    json.dump(self._cache, f, ensure_ascii=True, indent=2)
                os.replace(tmp_path, self.cache_path)
        except Exception as exc:
            logger.warning("Could not persist GenAI cache to %s: %s", self.cache_path, exc)

    def _cache_get(self, section: str, key: str) -> Optional[Dict[str, Any]]:
        if not self.cache_enabled:
            return None
        with self._cache_lock:
            value = self._cache.get(section, {}).get(key)
        return value if isinstance(value, dict) else None

    def _cache_set(self, section: str, key: str, value: Dict[str, Any]) -> None:
        if not self.cache_enabled:
            return
        with self._cache_lock:
            self._cache.setdefault(section, {})[key] = value
        self._persist_cache()

    @staticmethod
    def _hash_payload(payload: Dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _severity_cache_key(
        self,
        feature_values: np.ndarray,
        feature_names: List[str],
        confidence: float,
        model_name: str,
    ) -> str:
        payload = {
            "kind": "severity",
            "provider": self.provider,
            "model_name": self.model_name,
            "detector_model": model_name,
            "confidence": round(float(confidence), 6),
            "feature_names": feature_names,
            "feature_values": [round(float(v), 6) for v in np.asarray(feature_values).reshape(-1)],
        }
        return self._hash_payload(payload)

    def _deep_analysis_cache_key(
        self,
        feature_values: np.ndarray,
        feature_names: List[str],
        confidence: float,
        severity: str,
        attack_type: str,
        model_results: Dict[str, Any],
    ) -> str:
        model_snapshot_keys = [
            "rf_prediction", "rf_confidence", "xgb_prediction", "xgb_confidence",
            "lstm_prediction", "lstm_confidence", "tft_prediction", "tft_confidence",
            "final_prediction", "confidence", "label", "severity",
        ]
        payload = {
            "kind": "deep_analysis",
            "provider": self.provider,
            "model_name": self.model_name,
            "confidence": round(float(confidence), 6),
            "severity": severity,
            "attack_type": attack_type,
            "feature_names": feature_names,
            "feature_values": [round(float(v), 6) for v in np.asarray(feature_values).reshape(-1)],
            "model_results": {k: model_results.get(k) for k in model_snapshot_keys},
        }
        return self._hash_payload(payload)

    def _load_cached_severity(self, cache_key: str) -> Optional[SeverityResult]:
        cached = self._cache_get("severity", cache_key)
        if not cached:
            return None
        try:
            result = SeverityResult(**cached)
            result.source = "cache"
            return result
        except Exception as exc:
            logger.warning("Invalid cached severity entry for key %s: %s", cache_key[:8], exc)
            return None

    def _save_cached_severity(self, cache_key: str, result: SeverityResult) -> None:
        data = result.to_dict()
        data["source"] = "genai"
        self._cache_set("severity", cache_key, data)

    def _load_cached_analysis(self, cache_key: str) -> Optional[AnalysisResult]:
        cached = self._cache_get("deep_analysis", cache_key)
        if not cached:
            return None
        try:
            result = AnalysisResult(**cached)
            result.source = "cache"
            return result
        except Exception as exc:
            logger.warning("Invalid cached analysis entry for key %s: %s", cache_key[:8], exc)
            return None

    def _save_cached_analysis(self, cache_key: str, result: AnalysisResult) -> None:
        data = result.to_dict()
        data["source"] = "genai"
        self._cache_set("deep_analysis", cache_key, data)

    # ── Prediction ───────────────────────────────────────────

    def predict(
        self,
        feature_values: np.ndarray,
        feature_names: List[str],
        confidence: float = 1.0,
        model_name: str = "Ensemble",
    ) -> SeverityResult:
        """Predict severity for a single sample."""
        cache_key = self._severity_cache_key(
            feature_values=feature_values,
            feature_names=feature_names,
            confidence=confidence,
            model_name=model_name,
        )

        if self.has_api_key:
            try:
                summary = _fmt_features(feature_names, feature_values.tolist())
                prompt = SEVERITY_TEMPLATE.format(
                    model_name=model_name, confidence=confidence,
                    feature_summary=summary,
                )
                raw = self._call_llm(prompt)
                d = self._parse_json(raw)
                result = SeverityResult(
                    severity=self._validate_severity(d.get("severity", "Medium")),
                    attack_type=d.get("attack_type", "Unknown"),
                    explanation=d.get("explanation", ""),
                    mitigation=d.get("mitigation", ""),
                    risk_score=float(d.get("risk_score", 0.5)),
                    source="genai",
                    raw_response=raw,
                )
                self._save_cached_severity(cache_key, result)
                return result
            except Exception as exc:
                cached = self._load_cached_severity(cache_key)
                if cached is not None:
                    logger.info("LLM call failed (%s), using cached severity output", exc)
                    return cached
                logger.warning("LLM call failed (%s), using rule-based fallback", exc)

        cached = self._load_cached_severity(cache_key)
        if cached is not None:
            logger.info("Using cached severity output (API unavailable)")
            return cached

        return self._rule_based(feature_values, feature_names, confidence)

    def predict_batch(
        self,
        feature_matrix: np.ndarray,
        feature_names: List[str],
        confidences: Optional[np.ndarray] = None,
        model_name: str = "Ensemble",
    ) -> List[SeverityResult]:
        n = len(feature_matrix)
        if confidences is None:
            confidences = np.ones(n)
        return [
            self.predict(feature_matrix[i], feature_names, confidences[i], model_name)
            for i in range(n)
        ]

    # ── Deep Analysis ────────────────────────────────────────

    def deep_analyze(
        self,
        feature_values: np.ndarray,
        feature_names: List[str],
        confidence: float,
        severity: str,
        attack_type: str,
        model_results: Dict[str, Any],
    ) -> AnalysisResult:
        """Run a deep LLM-powered analysis on a detected attack."""
        cache_key = self._deep_analysis_cache_key(
            feature_values=feature_values,
            feature_names=feature_names,
            confidence=confidence,
            severity=severity,
            attack_type=attack_type,
            model_results=model_results,
        )

        summary = _fmt_features(feature_names, feature_values.tolist(), top_k=20)

        # Build model breakdown string
        model_display = {
            "rf": "Random Forest", "xgb": "XGBoost",
            "lstm": "LSTM (BiLSTM)", "tft": "Temporal Fusion Transformer",
        }
        models_used = []
        breakdown_lines = []
        for key in ["rf", "xgb", "lstm", "tft"]:
            pred = model_results.get(f"{key}_prediction")
            conf = model_results.get(f"{key}_confidence")
            name = model_display.get(key, key)
            if pred is not None:
                label = "Attack" if pred == 1 else "Benign"
                models_used.append(name)
                conf_str = f"{conf:.2%}" if conf is not None else "N/A"
                breakdown_lines.append(f"  - {name}: {label} (confidence: {conf_str})")

        model_breakdown = "\n".join(breakdown_lines) or "  (no per-model data)"
        models_str = ", ".join(models_used) or "Ensemble"

        if self.has_api_key:
            try:
                prompt = DEEP_ANALYSIS_TEMPLATE.format(
                    models_used=models_str,
                    confidence=confidence,
                    severity=severity,
                    attack_type=attack_type,
                    model_breakdown=model_breakdown,
                    feature_summary=summary,
                )
                raw = self._call_llm(prompt)
                d = self._parse_json(raw)
                result = AnalysisResult(
                    attack_profile=d.get("attack_profile", ""),
                    attack_vector=d.get("attack_vector", ""),
                    mitre_tactics=d.get("mitre_tactics", []),
                    mitre_techniques=d.get("mitre_techniques", []),
                    traffic_anomalies=d.get("traffic_anomalies", []),
                    network_impact=d.get("network_impact", ""),
                    estimated_intensity=d.get("estimated_intensity", "Unknown"),
                    kill_chain_phase=d.get("kill_chain_phase", ""),
                    response_playbook=d.get("response_playbook", []),
                    ioc_indicators=d.get("ioc_indicators", []),
                    historical_context=d.get("historical_context", ""),
                    risk_timeline=d.get("risk_timeline", ""),
                    confidence_assessment=d.get("confidence_assessment", ""),
                    executive_summary=d.get("executive_summary", ""),
                    source="genai",
                )
                self._save_cached_analysis(cache_key, result)
                return result
            except Exception as exc:
                cached = self._load_cached_analysis(cache_key)
                if cached is not None:
                    logger.info("Deep analysis LLM call failed (%s), using cached output", exc)
                    return cached
                logger.warning("Deep analysis LLM call failed (%s), using rule-based", exc)

        cached = self._load_cached_analysis(cache_key)
        if cached is not None:
            logger.info("Using cached deep analysis output (API unavailable)")
            return cached

        # Rule-based fallback for deep analysis
        return self._rule_deep_analysis(feature_values, feature_names, confidence, severity, attack_type)

    def _rule_deep_analysis(
        self, feature_values: np.ndarray, feature_names: List[str],
        confidence: float, severity: str, attack_type: str,
    ) -> AnalysisResult:
        """Rule-based fallback for deep analysis when LLM is unavailable."""
        abs_vals = np.abs(feature_values)
        mean_abs = float(np.mean(abs_vals))
        max_abs = float(np.max(abs_vals))

        # Identify top anomalous features
        pairs = sorted(zip(feature_names, feature_values.tolist()),
                        key=lambda p: abs(p[1]), reverse=True)
        anomalies = [f"{n}: z-score={v:.2f} (highly anomalous)" for n, v in pairs[:5] if abs(v) > 1.0]
        if not anomalies:
            anomalies = [f"{pairs[0][0]}: z-score={pairs[0][1]:.2f}"]

        if mean_abs > 3.0:
            intensity = "Extreme"
        elif mean_abs > 2.0:
            intensity = "High"
        elif mean_abs > 1.0:
            intensity = "Medium"
        else:
            intensity = "Low"

        return AnalysisResult(
            attack_profile=(
                f"Detected {attack_type} attack pattern with {confidence:.1%} ensemble confidence. "
                f"Mean feature deviation: {mean_abs:.2f}, max: {max_abs:.2f}."
            ),
            attack_vector=(
                "Volumetric flood attack" if "Flood" in attack_type
                else "Protocol-based DDoS attack with anomalous traffic patterns"
            ),
            mitre_tactics=["Impact (TA0040)", "Initial Access (TA0001)"],
            mitre_techniques=[
                "T1498: Network Denial of Service",
                "T1499: Endpoint Denial of Service",
                "T1498.001: Direct Network Flood",
            ],
            traffic_anomalies=anomalies,
            network_impact=(
                f"Severity: {severity}. Potential bandwidth exhaustion and service degradation "
                f"for affected endpoints."
            ),
            estimated_intensity=intensity,
            kill_chain_phase="Actions on Objectives (Stage 7)",
            response_playbook=[
                "1. Confirm attack via network monitoring dashboards (SIEM/NetFlow)",
                "2. Activate DDoS mitigation service (cloud scrubbing center)",
                "3. Apply emergency rate-limiting rules on edge routers/firewalls",
                "4. Enable SYN cookies and connection limits on affected servers",
                "5. Notify ISP upstream for potential blackhole routing",
                "6. Preserve traffic captures (PCAP) for forensic analysis",
                "7. Post-incident: update firewall rules and review capacity planning",
            ],
            ioc_indicators=[
                "Abnormal packet rates from multiple source IPs",
                "Unusual protocol distribution in flow data",
                "Asymmetric traffic patterns (high inbound, low outbound)",
            ],
            historical_context=(
                f"This pattern is consistent with common {attack_type} campaigns "
                f"observed in the CIC-DDoS2019 dataset."
            ),
            risk_timeline=(
                "If unmitigated, attack intensity may escalate within minutes. "
                "Secondary attack vectors may be deployed as distraction."
            ),
            confidence_assessment=(
                f"Analysis confidence: {'High' if confidence > 0.8 else 'Medium'}. "
                f"Based on ensemble model agreement and feature deviation patterns."
            ),
            executive_summary=(
                f"A {severity.lower()}-severity {attack_type} attack has been detected "
                f"with {confidence:.0%} confidence. Immediate mitigation is "
                f"{'critical' if severity in ('Critical', 'High') else 'recommended'}. "
                f"The attack shows {intensity.lower()} intensity based on traffic anomaly analysis."
            ),
            source="rule_based",
        )

    # ── Report ───────────────────────────────────────────────

    def generate_report(
        self,
        severity_results: List[SeverityResult],
        total_flows: int,
        model_name: str,
        metrics: Dict,
        feature_names: List[str],
        attack_features: Optional[np.ndarray] = None,
    ) -> SecurityReport:
        dist = {}
        for r in severity_results:
            dist[r.severity] = dist.get(r.severity, 0) + 1
        dist_str = "\n".join(
            f"  - {s}: {c} ({c / len(severity_results):.1%})"
            for s, c in sorted(dist.items())
        )
        if attack_features is not None and len(attack_features) > 0:
            means = np.mean(attack_features, axis=0)
            top_idx = np.argsort(np.abs(means))[-10:][::-1]
            feat_stats = "\n".join(
                f"  - {feature_names[i]}: mean={means[i]:.4f}" for i in top_idx
            )
        else:
            feat_stats = "  (not available)"

        if self.has_api_key:
            try:
                prompt = REPORT_TEMPLATE.format(
                    total_flows=total_flows,
                    attack_count=len(severity_results),
                    attack_pct=len(severity_results) / max(total_flows, 1),
                    model_name=model_name,
                    f1=metrics.get("f1_score", 0),
                    roc_auc=metrics.get("roc_auc", 0),
                    severity_distribution=dist_str,
                    feature_stats=feat_stats,
                )
                raw = self._call_llm(prompt)
                d = self._parse_json(raw)
                return SecurityReport(
                    overall_threat_level=d.get("overall_threat_level", "Unknown"),
                    executive_summary=d.get("executive_summary", ""),
                    technical_summary=d.get("technical_summary", ""),
                    top_recommendations=d.get("top_recommendations", []),
                    estimated_impact=d.get("estimated_impact", ""),
                )
            except Exception as exc:
                logger.warning("Report LLM failed (%s), using rule-based", exc)

        return self._rule_report(dist, total_flows, severity_results)

    # ── Rule-based fallback ──────────────────────────────────

    def _rule_based(
        self, feature_values: np.ndarray, feature_names: List[str], confidence: float
    ) -> SeverityResult:
        abs_vals = np.abs(feature_values)
        mean_abs = float(np.mean(abs_vals))
        max_abs = float(np.max(abs_vals))
        anomaly = min(1.0, mean_abs / 4.0)
        risk = 0.5 * anomaly + 0.5 * confidence
        attack_type = self._guess_type(feature_names, feature_values)

        if risk >= 0.80 or (mean_abs > 3.0 and confidence > 0.9):
            sev = "Critical"
            expl = (f"Extreme feature deviation (mean |z|={mean_abs:.2f}, "
                    f"max |z|={max_abs:.2f}) with {confidence:.1%} confidence.")
            mit = "Activate DDoS scrubbing / blackhole routing immediately."
        elif risk >= 0.60 or mean_abs > 2.0:
            sev = "High"
            expl = (f"Significant deviation (mean |z|={mean_abs:.2f}) suggests "
                    f"active attack with noticeable degradation.")
            mit = "Enable rate-limiting on affected ports; escalate to NOC."
        elif risk >= 0.35 or mean_abs > 1.0:
            sev = "Medium"
            expl = (f"Moderate deviation (mean |z|={mean_abs:.2f}). Likely "
                    f"low-to-moderate intensity attack.")
            mit = "Monitor traffic closely; prepare mitigation rules."
        else:
            sev = "Low"
            expl = (f"Minor deviation (mean |z|={mean_abs:.2f}). Possible "
                    f"reconnaissance or very low-rate attack.")
            mit = "Log the event for trend analysis."

        return SeverityResult(
            severity=sev, attack_type=attack_type, explanation=expl,
            mitigation=mit, risk_score=round(risk, 4), source="rule_based",
        )

    @staticmethod
    def _guess_type(names, vals):
        lnames = [n.lower() for n in names]
        d = dict(zip(lnames, vals))
        scores = {
            "SYN Flood": sum(abs(d.get(k, 0)) for k in
                            ["syn flag count", "syn flag number"] if k in d),
            "UDP Flood": sum(abs(d.get(k, 0)) for k in
                            ["protocol", "fwd header length"] if k in d),
            "HTTP Flood": sum(abs(d.get(k, 0)) for k in
                             ["fwd seg size min", "subflow fwd bytes"] if k in d),
        }
        best = max(scores, key=scores.get)
        return best if scores[best] >= 0.5 else "Generic DDoS"

    def _rule_report(self, dist, total_flows, results):
        n = len(results)
        pct = n / max(total_flows, 1)
        if dist.get("Critical", 0) > 0:
            level = "Critical"
        elif dist.get("High", 0) > n * 0.3:
            level = "High"
        elif dist.get("Medium", 0) > n * 0.5:
            level = "Medium"
        else:
            level = "Low"
        return SecurityReport(
            overall_threat_level=level,
            executive_summary=(
                f"Out of {total_flows:,} flows, {n:,} ({pct:.1%}) were attacks. "
                f"Highest severity: {'Critical' if dist.get('Critical') else level}."
            ),
            technical_summary=(
                "Severity breakdown — " +
                ", ".join(f"{k}: {v}" for k, v in sorted(dist.items())) +
                f". Avg risk score: {np.mean([r.risk_score for r in results]):.3f}."
            ),
            top_recommendations=[
                "Deploy rate-limiting and geo-fencing on edge routers.",
                "Enable SYN cookie protection on all public-facing servers.",
                "Review firewall rules for stale allow-list entries.",
            ],
            estimated_impact=(
                "Potential service disruption for external-facing apps "
                "if intensity increases."
            ),
        )
