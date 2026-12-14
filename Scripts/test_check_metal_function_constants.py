#!/usr/bin/env python3
"""Unit tests for Scripts/check_metal_function_constants.py."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_metal_function_constants as checker


class CheckMetalFunctionConstantsTests(unittest.TestCase):
    def test_unique_indices_pass(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.metal").write_text(
                "constant uint FC_A [[function_constant(10)]];\n"
                "constant bool FC_B [[function_constant(11)]];\n"
            )
            (root / "b.metal").write_text(
                "constant uint FC_C [[function_constant(12)]];\n"
            )
            self.assertEqual(checker.find_collisions(root), [])
            self.assertEqual(checker.main([str(root)]), 0)

    def test_duplicate_index_with_different_names_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.metal").write_text(
                "constant bool FC_INT4_ALIGNED4 [[function_constant(29)]];\n"
            )
            (root / "b.metal").write_text(
                "constant bool FC_LOCAL_THING [[function_constant(29)]];\n"
            )
            problems = checker.find_collisions(root)
            self.assertEqual(len(problems), 1)
            self.assertIn("function_constant(29)", problems[0])
            self.assertIn("FC_INT4_ALIGNED4", problems[0])
            self.assertIn("FC_LOCAL_THING", problems[0])
            self.assertEqual(checker.main([str(root)]), 1)

    def test_same_name_same_index_is_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.metal").write_text("constant uint FC_SHARED [[function_constant(40)]];\n")
            (root / "b.metal").write_text("constant uint FC_SHARED [[function_constant(40)]];\n")
            self.assertEqual(checker.find_collisions(root), [])

    def test_comments_are_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.metal").write_text(
                "// constant uint FC_OLD [[function_constant(79)]];\n"
                "/* constant uint FC_OLDER [[function_constant(79)]]; */\n"
                "constant bool FC_INT8_U16 [[function_constant(79)]];\n"
            )
            self.assertEqual(checker.find_collisions(root), [])

    def test_declaration_wrapped_across_lines_is_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.metal").write_text("constant bool FC_INT4_ALIGNED4 [[function_constant(29)]];\n")
            (root / "b.metal").write_text(
                "// header\n"
                "constant bool FC_OTHER\n"
                "    [[function_constant(29)]];\n"
            )
            problems = checker.find_collisions(root)
            self.assertEqual(len(problems), 1)
            self.assertIn("FC_OTHER (b.metal:2)", problems[0])

    def test_repository_shaders_have_no_collisions(self) -> None:
        self.assertEqual(checker.find_collisions(checker.DEFAULT_METAL_DIR), [])


if __name__ == "__main__":
    unittest.main()
