"""Regime classification — percentile rule and Nemotron adapter."""

from __future__ import annotations

import json
import re
from typing import Protocol

from quanthack.config import Settings
from quanthack.schemas import RegimeDecision, RegimeFeatures


class RegimeClassifier(Protocol):
    def classify(self, features: RegimeFeatures) -> RegimeDecision: ...


class PercentileRegimeClassifier:
    """Rule-based regime: volatile if rolling vol exceeds pair 70th percentile."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.percentile = float(settings.defaults.get("vol_percentile", 70))

    def threshold_for(self, instrument: str) -> float:
        thresholds = self.settings.params.get("vol_thresholds", {})
        if instrument in thresholds:
            return float(thresholds[instrument])
        # Conservative default until backtest populates thresholds
        return 0.0005

    def classify(self, features: RegimeFeatures) -> RegimeDecision:
        threshold = self.threshold_for(features.instrument)
        is_volatile = features.rolling_vol > threshold
        distance = abs(features.rolling_vol - threshold)
        confidence = min(0.99, 0.5 + distance / max(threshold, 1e-8))
        return RegimeDecision(
            instrument=features.instrument,
            regime="volatile" if is_volatile else "stable",
            confidence=confidence,
        )


class NemotronRegimeClassifier:
    """Nemotron JSON regime classification via local transformers or hosted endpoint."""

    PROMPT_TEMPLATE = (
        "Classify market regime as volatile or stable. "
        "Respond ONLY with JSON: {{\"regime\": \"volatile\"|\"stable\", \"confidence\": 0.0-1.0}}\n"
        "Instrument: {instrument}\n"
        "rolling_vol: {rolling_vol:.8f}\n"
        "trend_slope: {trend_slope:.8f}\n"
        "atr: {atr:.8f}\n"
    )

    def __init__(self, settings: Settings, fallback: PercentileRegimeClassifier | None = None):
        self.settings = settings
        self.fallback = fallback or PercentileRegimeClassifier(settings)
        self._model = None
        self._tokenizer = None

    def _load_local_model(self):
        if self._model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_name = self.settings.nemotron_model
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto")

    def _parse_json_response(self, text: str) -> RegimeDecision | None:
        match = re.search(r"\{[^{}]+\}", text)
        if not match:
            return None
        try:
            data = json.loads(match.group())
            regime = data.get("regime", "stable")
            if regime not in ("volatile", "stable"):
                regime = "stable"
            confidence = float(data.get("confidence", 0.5))
            confidence = max(0.0, min(1.0, confidence))
            return RegimeDecision(
                instrument="",
                regime=regime,
                confidence=confidence,
            )
        except (json.JSONDecodeError, TypeError, ValueError):
            return None

    def _classify_hosted(self, features: RegimeFeatures) -> RegimeDecision:
        """Classify via an OpenAI-compatible endpoint (e.g. NVIDIA build.nvidia.com)."""
        url = self.settings.nemotron_base_url
        if not url:
            return self.fallback.classify(features)
        prompt = self.PROMPT_TEMPLATE.format(
            instrument=features.instrument,
            rolling_vol=features.rolling_vol,
            trend_slope=features.trend_slope,
            atr=features.atr,
        )
        try:
            from openai import OpenAI

            client = OpenAI(
                base_url=url,
                api_key=self.settings.nemotron_api_key or "not-needed",
                timeout=60.0,
            )
            resp = client.chat.completions.create(
                model=self.settings.nemotron_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                top_p=0.95,
                max_tokens=512,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            text = resp.choices[0].message.content or ""
        except Exception:
            return self.fallback.classify(features)

        parsed = self._parse_json_response(text)
        if parsed is None:
            return self.fallback.classify(features)
        parsed.instrument = features.instrument
        return parsed

    def _classify_local(self, features: RegimeFeatures) -> RegimeDecision:
        try:
            self._load_local_model()
        except Exception:
            return self.fallback.classify(features)

        prompt = self.PROMPT_TEMPLATE.format(
            instrument=features.instrument,
            rolling_vol=features.rolling_vol,
            trend_slope=features.trend_slope,
            atr=features.atr,
        )
        inputs = self._tokenizer.encode(prompt, return_tensors="pt").to(self._model.device)
        outputs = self._model.generate(inputs, max_new_tokens=64, do_sample=False)
        text = self._tokenizer.decode(outputs[0], skip_special_tokens=True)
        parsed = self._parse_json_response(text)
        if parsed is None:
            return self.fallback.classify(features)
        parsed.instrument = features.instrument
        return parsed

    def classify(self, features: RegimeFeatures) -> RegimeDecision:
        if self.settings.nemotron_base_url:
            return self._classify_hosted(features)
        if self.settings.nemotron_model:
            return self._classify_local(features)
        return self.fallback.classify(features)


def build_regime_classifier(settings: Settings, use_nemotron: bool = False) -> RegimeClassifier:
    percentile = PercentileRegimeClassifier(settings)
    if use_nemotron and (settings.nemotron_base_url or settings.nemotron_model):
        return NemotronRegimeClassifier(settings, fallback=percentile)
    return percentile
