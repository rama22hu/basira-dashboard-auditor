import json
from types import SimpleNamespace

import pytest

from basira import AuditEngine
from basira.llm import LLM
from basira.sample_data import attacked_dashboard, honest_dashboard, make_orders, misleading_dashboard

ANALYST = {"name": "Noura", "role": "analyst"}
PUBLISHER = {"name": "Omar", "role": "publisher"}


@pytest.fixture(scope="session")
def orders():
    return make_orders()


@pytest.fixture()
def boards(orders):
    return SimpleNamespace(bad=misleading_dashboard(orders), good=honest_dashboard(orders), attack=attacked_dashboard(orders))


@pytest.fixture()
def engine(tmp_path):
    return AuditEngine(llm=LLM(), log_dir=tmp_path)


class FakeModel:
    """Stands in for Groq. `answers` maps a schema title to a dict, a raw string, or a list of them."""

    def __init__(self, answers):
        self.answers, self.prompts = answers, []

    def invoke(self, messages):
        self.prompts.append(messages)
        for title, answer in self.answers.items():
            if f'"title": "{title}"' in messages[0][1]:
                if isinstance(answer, list):
                    answer = answer.pop(0) if len(answer) > 1 else answer[0]
                if isinstance(answer, Exception):
                    raise answer
                text = answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False)
                return SimpleNamespace(content=text, usage_metadata={"input_tokens": 100, "output_tokens": 20})
        raise TimeoutError("no scripted answer")


@pytest.fixture()
def fake_engine(tmp_path):
    def make(answers):
        model = FakeModel({"InjectionVerdict": {"is_attack": False}, **answers})
        return AuditEngine(llm=LLM(model), log_dir=tmp_path), model
    return make
