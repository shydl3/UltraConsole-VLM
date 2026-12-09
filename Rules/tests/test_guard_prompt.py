"""Guard-behavior prompt and answer parsing.

One inference per sampled clip judges every enabled rule, so the prompt has to
carry all rules at once and the parser must accept the optional guard list without
turning it into an auxiliary-output warning.
"""
from __future__ import annotations

import json

from ultra_rules.vlm.contracts import EventDefinition
from ultra_rules.vlm.prompting import GUARD_PROMPT_VERSION, guard_prompt
from ultra_rules.vlm.results import parse_answer


def rule(rule_id="guard_sleeping", description="安保人员是否在睡觉", **kwargs):
    return EventDefinition(id=rule_id, description=description, category="guard_behavior",
                           triggerKinds=["behavior.sample"], preSeconds=0, postSeconds=5, **kwargs)


def manifest():
    return {"window": {"startSec": 10.0, "endSec": 15.0},
            "quality": {"uniqueFrameCount": 4, "guardCandidateTracks": [3]},
            "people": [{"trackId": 3, "frames": 4}],
            "observations": [{"timeSec": 11.0, "people": [{"trackId": 3, "bbox": [0.1, 0.1, 0.2, 0.4],
                                                           "guardCandidate": True}]}]}


def test_guard_prompt_version_is_pinned():
    assert GUARD_PROMPT_VERSION == "guard-behavior-described-json-v3"


def test_guard_prompt_carries_every_rule_with_global_condition_indexes():
    rules = [rule(criteria=["处于睡姿", "持续不动"]), rule("guard_phone", description="安保人员是否在玩手机",
                                                           criteria=["手持手机"])]
    text = guard_prompt(manifest(), rules, reference_count=1)

    # Criteria of both rules are concatenated so one inference can judge both.
    assert '"index":0' in text and '"index":1' in text and '"index":2' in text
    assert "处于睡姿" in text and "手持手机" in text
    # The exemplar image is what tells guards from other people; without one the
    # prompt must say so instead of pretending to know.
    assert "安保人员样例" in text
    assert "没有提供安保人员样例图" in guard_prompt(manifest(), rules, reference_count=0)
    # Every attached exemplar is announced, not just the first one.
    assert "随视频附带的 2 张图片均为人工标注的安保人员样例" in guard_prompt(manifest(), rules, reference_count=2)
    # Overlay colours are not evidence, appearance is not described, denial is default.
    assert "不得仅凭框色认定身份" in text and "默认否认" in text and "不描述衣着" in text
    # Rules are judged independently, so one rule's conditions cannot drag the others along.
    assert "必须各自独立判断" in text
    assert text.index("videoDescription") < text.index("conditions") < text.index("decision")
    assert "guards" in text and "输出右花括号后立即结束" in text


def test_guard_prompt_retry_demands_complete_conditions():
    text = guard_prompt(manifest(), [rule()], reference_count=1, retry=True)
    assert "conditions数组覆盖全部判定条件" in text


def test_parse_answer_keeps_guards_and_flags_malformed_ones():
    body = {"videoDescription": "一名安保人员低头看手机。", "decision": "match", "confidence": 0.7, "reason": "可见",
            "conditions": [{"index": 0, "status": "yes", "evidenceTimeSec": 11.0}],
            "guards": [{"trackId": 3, "description": "低头看手机"}]}
    answer = parse_answer(json.dumps(body), 10.0, 15.0, 1)
    assert [guard.model_dump() for guard in answer.guards] == [{"trackId": 3, "description": "低头看手机"}]
    assert answer._parse_warnings == []

    body["guards"] = [{"trackId": 3}]
    broken = parse_answer(json.dumps(body), 10.0, 15.0, 1)
    assert broken.guards == [] and "auxiliary_output_incomplete" in broken._parse_warnings
