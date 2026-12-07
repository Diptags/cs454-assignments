"""Sanity checks for the student submission interface.

These tests verify that:
  1. NaiveBaseline answers all structural questions correctly.
  2. MyRepresentation satisfies the abstract contract (once implemented).

Run with:  pytest tests/
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# ---------------------------------------------------------------------------
# Tiny synthetic repository fixture
# ---------------------------------------------------------------------------

_REPO_FILES: dict[str, str] = {
    "animals.py": '''\
import os

class Animal:
    """Base class for all animals."""

    def __init__(self, name: str) -> None:
        self.name = name

    def speak(self) -> str:
        raise NotImplementedError

    @property
    def label(self) -> str:
        return self.name.lower()

    @staticmethod
    def kingdom() -> str:
        return "Animalia"


class Dog(Animal):
    """A domestic dog."""

    def speak(self) -> str:
        return "Woof"

    @classmethod
    def create(cls, name: str) -> "Dog":
        return cls(name)


class Cat(Animal):
    def speak(self) -> str:
        return "Meow"
''',
    "main.py": '''\
from animals import Dog, Cat

def greet(animal):
    print(animal.speak())

def run_demo():
    d = Dog.create("Rex")
    c = Cat("Whiskers")
    greet(d)
    greet(c)
    try:
        risky()
    except ValueError as e:
        print(e)

def risky():
    raise ValueError("oops")
''',
    "utils.py": '''\
import os
import os.path

def helper() -> None:
    """A utility with no return value."""
    pass

async def async_helper() -> None:
    pass
''',
}


@pytest.fixture(scope="module")
def tiny_repo(tmp_path_factory):
    """Write the synthetic repo to a temp dir and return its path."""
    root = tmp_path_factory.mktemp("tiny_repo")
    for name, content in _REPO_FILES.items():
        (root / name).write_text(content, encoding="utf-8")
    return str(root)


# ---------------------------------------------------------------------------
# NaiveBaseline tests
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def baseline(tiny_repo):
    from repo_understand.baseline import NaiveBaseline
    b = NaiveBaseline()
    b.build(tiny_repo)
    return b


def ans(baseline, template_id: str, params: dict):
    """Helper to call baseline.answer with a dummy question_id."""
    return baseline.answer("test_q", template_id, params, "any")


class TestS1DefinitionLocation:
    def test_s1_1_function_file(self, baseline):
        assert ans(baseline, "S1.1", {"func": "greet"}) == "main.py"

    def test_s1_1_method_returns_file(self, baseline):
        # `speak` is in multiple files → may return any; we just want a string
        result = ans(baseline, "S1.1", {"func": "helper"})
        assert result == "utils.py"

    def test_s1_2_class_file(self, baseline):
        assert ans(baseline, "S1.2", {"cls": "Dog"}) == "animals.py"

    def test_s1_4_functions_in_file(self, baseline):
        result = ans(baseline, "S1.4", {"file": "main.py"})
        assert isinstance(result, list)
        assert "greet" in result
        assert "run_demo" in result
        assert result == sorted(result)

    def test_s1_5_classes_in_file(self, baseline):
        result = ans(baseline, "S1.5", {"file": "animals.py"})
        assert "Dog" in result and "Cat" in result and "Animal" in result

    def test_s1_6_methods_of_class(self, baseline):
        result = ans(baseline, "S1.6", {"cls": "Animal", "file": "animals.py"})
        assert "speak" in result and "__init__" in result and "label" in result


class TestS2ImportAnalysis:
    def test_s2_1_direct_import(self, baseline):
        result = ans(baseline, "S2.1", {"module": "os"})
        assert "utils.py" in result

    def test_s2_2_from_import(self, baseline):
        result = ans(baseline, "S2.2", {"module": "animals"})
        assert "main.py" in result

    def test_s2_3_specific_name(self, baseline):
        result = ans(baseline, "S2.3", {"module": "animals", "name": "Dog"})
        assert "main.py" in result


class TestS3CallGraph:
    def test_s3_1_call_sites(self, baseline):
        result = ans(baseline, "S3.1", {"func": "greet"})
        assert isinstance(result, list)
        assert any(loc["file"] == "main.py" for loc in result)

    def test_s3_1_sorted(self, baseline):
        result = ans(baseline, "S3.1", {"func": "greet"})
        keys = [(l["file"], l["line"]) for l in result]
        assert keys == sorted(keys)

    def test_s3_2_callers_of_greet(self, baseline):
        result = ans(baseline, "S3.2", {"func": "greet"})
        assert "run_demo" in result

    def test_s3_5_call_from_to(self, baseline):
        result = ans(baseline, "S3.5", {"caller": "run_demo", "callee": "greet"})
        assert "main.py" in result


class TestS5ClassHierarchy:
    def test_s5_1_bases_of_dog(self, baseline):
        result = ans(baseline, "S5.1", {"cls": "Dog", "file": "animals.py"})
        assert "Animal" in result

    def test_s5_2_subclasses_of_animal(self, baseline):
        result = ans(baseline, "S5.2", {"cls": "Animal"})
        assert "Dog" in result and "Cat" in result

    def test_s5_3_transitive(self, baseline):
        result = ans(baseline, "S5.3", {"cls": "Animal"})
        assert "Dog" in result and "Cat" in result


class TestS6ExceptionAnalysis:
    def test_s6_1_handler_locations(self, baseline):
        result = ans(baseline, "S6.1", {"exc": "ValueError"})
        assert any(l["file"] == "main.py" for l in result)

    def test_s6_2_raise_locations(self, baseline):
        result = ans(baseline, "S6.2", {"exc": "ValueError"})
        assert any(l["file"] == "main.py" for l in result)

    def test_s6_3_bare_excepts_none_in_tiny_repo(self, baseline):
        result = ans(baseline, "S6.3", {})
        assert result == []

    def test_s6_5_custom_exceptions(self, baseline):
        # tiny repo has no custom exception classes → empty list
        result = ans(baseline, "S6.5", {})
        assert isinstance(result, list)


class TestS7DecoratorAnalysis:
    def test_s7_4_property_methods(self, baseline):
        result = ans(baseline, "S7.4", {})
        assert "label" in result

    def test_s7_5a_staticmethods(self, baseline):
        result = ans(baseline, "S7.5a", {})
        assert "kingdom" in result

    def test_s7_5b_classmethods(self, baseline):
        result = ans(baseline, "S7.5b", {})
        assert "create" in result


class TestS8TypeAnnotations:
    def test_s8_1_return_type_str(self, baseline):
        result = ans(baseline, "S8.1", {"return_type": "str"})
        assert "speak" in result or "label" in result

    def test_s8_3_unannotated(self, baseline):
        result = ans(baseline, "S8.3", {})
        assert "greet" in result     # greet has no return annotation


class TestS9ControlFlow:
    def test_s9_3_async_functions(self, baseline):
        result = ans(baseline, "S9.3", {})
        assert "async_helper" in result


# ---------------------------------------------------------------------------
# Interface contract tests (run against MyRepresentation once implemented)
# ---------------------------------------------------------------------------

class TestMyRepresentationContract:
    """These tests verify the shape of answers, not correctness.

    They will be SKIPPED while your solution raises NotImplementedError.
    """

    @pytest.fixture(scope="class")
    def my_rep(self, tiny_repo):
        from repo_understand.solution import MyRepresentation
        rep = MyRepresentation()
        try:
            rep.build(tiny_repo)
        except NotImplementedError:
            pytest.skip("build() not yet implemented")
        return rep

    def _ans(self, rep, tid, params):
        return rep.answer("t", tid, params, "any")

    def test_s1_1_returns_str_or_none(self, my_rep):
        result = self._ans(my_rep, "S1.1", {"func": "greet"})
        assert result is None or isinstance(result, str)

    def test_s1_4_returns_sorted_list(self, my_rep):
        result = self._ans(my_rep, "S1.4", {"file": "main.py"})
        if result is None:
            return
        assert isinstance(result, list)
        assert result == sorted(result)

    def test_s3_1_returns_location_list(self, my_rep):
        result = self._ans(my_rep, "S3.1", {"func": "greet"})
        if result is None:
            return
        assert isinstance(result, list)
        for loc in result:
            assert "file" in loc and "line" in loc

    def test_s5_3_transitive(self, my_rep):
        result = self._ans(my_rep, "S5.3", {"cls": "Animal"})
        if result is None:
            return
        assert isinstance(result, list)
        # Dog and Cat should both be descendants of Animal
        assert "Dog" in result and "Cat" in result
