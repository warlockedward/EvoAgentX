from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from ...benchmark.measures import exact_match_score, f1_score
from .client import FastGPTClient


@dataclass(frozen=True)
class FastGPTSample:
    id: str
    question: str
    answers: List[str]
    variables: Optional[Dict[str, Any]] = None
    checks: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class FastGPTEvalConfig:
    chat_id_prefix: str = "eval"
    detail: bool = True
    max_samples: Optional[int] = None
    trace_modules: bool = False


@dataclass
class FastGPTSampleResult:
    sample_id: str
    question: str
    prediction: str
    answers: List[str]
    em: float
    f1: float
    checks_pass: Optional[bool]
    checks_detail: Optional[Dict[str, Any]]
    latency_s: float
    cost_points: Optional[float]
    tokens: Optional[int]
    response_data: Optional[Any]
    raw: Dict[str, Any]
    error: Optional[str] = None


@dataclass
class FastGPTEvalReport:
    summary: Dict[str, Any]
    samples: List[FastGPTSampleResult]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "summary": self.summary,
            "samples": [s.__dict__ for s in self.samples],
        }


class FastGPTEvalRunner:
    def __init__(self, client: FastGPTClient, config: Optional[FastGPTEvalConfig] = None):
        self.client = client
        self.config = config or FastGPTEvalConfig()

    def evaluate(self, dataset: List[FastGPTSample]) -> FastGPTEvalReport:
        samples = dataset[: self.config.max_samples] if self.config.max_samples else list(dataset)
        results: List[FastGPTSampleResult] = []

        for i, s in enumerate(samples):
            chat_id = f"{self.config.chat_id_prefix}-{int(time.time())}-{i}"
            started = time.time()
            try:
                raw = self.client.chat_completions(
                    chat_id=chat_id,
                    messages=[{"role": "user", "content": s.question}],
                    variables=s.variables,
                    detail=self.config.detail,
                )
                latency_s = time.time() - started
                prediction, response_data = _extract_prediction_and_response_data(raw)
                em, f1 = _score(prediction, s.answers) if s.answers else (0.0, 0.0)
                checks_pass, checks_detail = _eval_checks(prediction, s.checks)
                points, tokens = _extract_costs(response_data)
                if self.config.trace_modules and response_data:
                    _print_module_trace(response_data)
                results.append(
                    FastGPTSampleResult(
                        sample_id=s.id,
                        question=s.question,
                        prediction=prediction,
                        answers=s.answers,
                        em=em,
                        f1=f1,
                        checks_pass=checks_pass,
                        checks_detail=checks_detail,
                        latency_s=latency_s,
                        cost_points=points,
                        tokens=tokens,
                        response_data=response_data,
                        raw=raw,
                    )
                )
            except Exception as e:
                latency_s = time.time() - started
                results.append(
                    FastGPTSampleResult(
                        sample_id=s.id,
                        question=s.question,
                        prediction="",
                        answers=s.answers,
                        em=0.0,
                        f1=0.0,
                        checks_pass=False if s.checks else None,
                        checks_detail={"error": "request_failed"} if s.checks else None,
                        latency_s=latency_s,
                        cost_points=None,
                        tokens=None,
                        response_data=None,
                        raw={},
                        error=f"{type(e).__name__}: {e}",
                    )
                )

        summary = _aggregate(results)
        return FastGPTEvalReport(summary=summary, samples=results)


def load_jsonl(path: str) -> List[FastGPTSample]:
    out: List[FastGPTSample] = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            sid = str(obj.get("id") or idx)
            q = str(obj["question"])
            answers = obj.get("answers")
            if isinstance(answers, str):
                answers = [answers]
            if answers is None:
                answers = []
            variables = obj.get("variables")
            checks = obj.get("checks")
            out.append(FastGPTSample(id=sid, question=q, answers=list(answers), variables=variables, checks=checks))
    return out


def save_report(report: FastGPTEvalReport, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, indent=2, ensure_ascii=False)


def _score(prediction: str, answers: List[str]) -> Tuple[float, float]:
    em = max(exact_match_score(prediction, a) for a in answers)
    f1 = max(f1_score(prediction, a) for a in answers)
    return em, f1


def _extract_prediction_and_response_data(raw: Dict[str, Any]) -> Tuple[str, Optional[Any]]:
    choices = raw.get("choices") or []
    prediction = ""
    if choices:
        msg = choices[0].get("message") if isinstance(choices[0], dict) else None
        if isinstance(msg, dict):
            content = msg.get("content")
            if isinstance(content, list):
                parts: List[str] = []
                for c in content:
                    if isinstance(c, dict) and c.get("type") == "text":
                        t = c.get("text")
                        if isinstance(t, dict):
                            parts.append(str(t.get("content") or ""))
                        else:
                            parts.append(str(t or ""))
                    elif isinstance(c, str):
                        parts.append(c)
                prediction = "\n".join([p for p in parts if p.strip()])
            else:
                prediction = str(content or "")

    response_data = raw.get("responseData")
    if prediction and response_data is not None:
        return prediction, response_data

    if response_data and isinstance(response_data, list):
        for item in reversed(response_data):
            if isinstance(item, dict) and item.get("moduleType") == "chatNode":
                ans = item.get("answer")
                if ans:
                    prediction = str(ans)
                    break
    return prediction, response_data


def _extract_costs(response_data: Optional[Any]) -> Tuple[Optional[float], Optional[int]]:
    if not response_data or not isinstance(response_data, list):
        return None, None
    points = 0.0
    tokens = 0
    has_points = False
    has_tokens = False
    for item in response_data:
        if not isinstance(item, dict):
            continue
        if "totalPoints" in item:
            try:
                points += float(item["totalPoints"])
                has_points = True
            except Exception:
                pass
        elif "price" in item:
            try:
                points += float(item["price"])
                has_points = True
            except Exception:
                pass
        if "tokens" in item:
            try:
                tokens += int(item["tokens"])
                has_tokens = True
            except Exception:
                pass
    return (points if has_points else None), (tokens if has_tokens else None)


def _print_module_trace(response_data: Any) -> None:
    if not isinstance(response_data, list):
        return
    for item in response_data:
        if not isinstance(item, dict):
            continue
        module_type = item.get("moduleType") or item.get("moduleName") or "unknown"
        points = item.get("totalPoints", item.get("price"))
        tokens = item.get("tokens")
        rt = item.get("runningTime")
        print(f"[fastgpt.module] type={module_type} points={points} tokens={tokens} runningTime={rt}", flush=True)


def _aggregate(results: List[FastGPTSampleResult]) -> Dict[str, Any]:
    n = len(results)
    ok = [r for r in results if not r.error]
    em = sum(r.em for r in results) / n if n else 0.0
    f1 = sum(r.f1 for r in results) / n if n else 0.0
    avg_latency = sum(r.latency_s for r in results) / n if n else 0.0
    points_list = [r.cost_points for r in results if r.cost_points is not None]
    tokens_list = [r.tokens for r in results if r.tokens is not None]
    checks_list = [r.checks_pass for r in results if r.checks_pass is not None]
    return {
        "samples": n,
        "success": len(ok),
        "failed": n - len(ok),
        "em": em,
        "f1": f1,
        "checks_pass_rate": (sum(1 for x in checks_list if x) / len(checks_list)) if checks_list else None,
        "avg_latency_s": avg_latency,
        "avg_points": (sum(points_list) / len(points_list)) if points_list else None,
        "avg_tokens": (sum(tokens_list) / len(tokens_list)) if tokens_list else None,
    }


def _eval_checks(prediction: str, checks: Optional[Dict[str, Any]]) -> Tuple[Optional[bool], Optional[Dict[str, Any]]]:
    if not checks:
        return None, None
    must = checks.get("must_contain") or []
    forbid = checks.get("forbid") or []
    must_re = checks.get("must_match") or []
    forbid_re = checks.get("forbid_match") or []

    detail: Dict[str, Any] = {"must_contain": [], "forbid": [], "must_match": [], "forbid_match": []}
    ok = True

    for s in must:
        hit = str(s) in prediction
        detail["must_contain"].append({"text": s, "hit": hit})
        ok = ok and hit
    for s in forbid:
        hit = str(s) in prediction
        detail["forbid"].append({"text": s, "hit": hit})
        ok = ok and (not hit)
    for pat in must_re:
        try:
            m = re.search(str(pat), prediction, flags=re.IGNORECASE | re.MULTILINE)
            hit = m is not None
        except re.error:
            hit = False
        detail["must_match"].append({"pattern": pat, "hit": hit})
        ok = ok and hit
    for pat in forbid_re:
        try:
            m = re.search(str(pat), prediction, flags=re.IGNORECASE | re.MULTILINE)
            hit = m is not None
        except re.error:
            hit = False
        detail["forbid_match"].append({"pattern": pat, "hit": hit})
        ok = ok and (not hit)

    return ok, detail
