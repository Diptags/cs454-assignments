"""Abstract contract every student submission must satisfy.

DO NOT MODIFY THIS FILE.

Your implementation goes in solution.py.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class RepositoryRepresentation(ABC):
    """Base class for a repository understanding system.

    Lifecycle
    ---------
    1. ``build(repo_path)`` is called **once** with the absolute path to the
       target repository.  You may spend as much time as you need here to build
       your internal representation (parse files, build graphs, embed text, …).

    2. ``answer(question_id, template_id, params, answer_type)`` is called for
       each benchmark question, independently and in arbitrary order.
       It must return within **10 seconds** per question.
       Return ``None`` to skip a question (you receive 0 for that question).

    Answer shapes
    -------------
    The ``answer_type`` argument tells you what Python value to return:

    ============== ===========================================
    answer_type    return value
    ============== ===========================================
    single_file    ``str``  — e.g. ``"src/parser.py"``
    file_list      ``list[str]`` — sorted relative paths
    string_list    ``list[str]`` — sorted names
    location_list  ``list[{"file": str, "line": int}]`` — sorted by (file, line)
    boolean        ``bool``
    integer        ``int``
    ============== ===========================================

    All list answers must be **lexicographically sorted**.
    For ``location_list`` sort by ``file`` first, then ``line``.

    Parameters passed to ``answer``
    --------------------------------
    template_id : str
        Identifies the question type (e.g. ``"S1.1"``, ``"S3.5"``).
        See ``docs/question_types.md`` for the full catalogue.
    params : dict
        Named parameters for this question instance.
        Keys vary by template — e.g. ``{"func": "parse_args"}`` for S1.1.
    answer_type : str
        One of the strings in the table above.
    question_id : str
        Unique identifier for the specific question (for logging / debugging).
    """

    @abstractmethod
    def build(self, repo_path: str) -> None:
        """Build your representation from the repository at *repo_path*."""

    @abstractmethod
    def answer(
        self,
        question_id: str,
        template_id: str,
        params: dict[str, Any],
        answer_type: str,
    ) -> Any:
        """Answer one benchmark question.  Return ``None`` to skip."""
        return None
