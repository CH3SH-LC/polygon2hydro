from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from p2h.hydro import run_twice


INTERACTOR = """\
#include "testlib.h"
#include <vector>
int main(int argc, char* argv[])
{
    registerInteraction(argc, argv);
    tout << inf.readInt() << '\\n';
    quitf(_ok, "interactor done");
}
"""

CHECKER = """\
#include "testlib.h"
#include <string>
int main(int argc, char* argv[])
{
    registerTestlibCmd(argc, argv);
    if (ouf.readInt() != ans.readInt()) quitf(_wa, "different");
    quitf(_ok, "same");
}
"""


def _build(*, run_count: int = 2, runs=frozenset({1})) -> str:
    return run_twice.build_checker_source(
        interactor_source=INTERACTOR,
        checker_source=CHECKER,
        run_count=run_count,
        interactor_runs=runs,
    )


class TestCheckerSource(unittest.TestCase):
    def test_is_deterministic(self) -> None:
        self.assertEqual(_build(), _build())

    def test_entry_points_are_renamed_and_exported(self) -> None:
        source = _build()
        self.assertIn("namespace p2h_interactor_impl {", source)
        self.assertIn("#define main p2h_polygon_interactor_entry", source)
        self.assertIn("namespace p2h_checker_impl {", source)
        self.assertIn("#define main p2h_polygon_checker_entry", source)
        self.assertIn("using p2h_interactor_impl::p2h_polygon_interactor_entry;", source)
        self.assertIn("using p2h_checker_impl::p2h_polygon_checker_entry;", source)
        # Exactly one program entry point: the checker dispatches to the renamed
        # originals, which ``#define main`` rewrites at compile time.
        self.assertEqual(source.count("return p2h_checker_impl::run(argc, argv);"), 1)

    def test_includes_are_hoisted_out_of_the_namespaces(self) -> None:
        source = _build()
        interactor_start = source.index("namespace p2h_interactor_impl {")
        interactor_end = source.index("}  // namespace p2h_interactor_impl")
        checker_start = source.index("namespace p2h_checker_impl {")
        checker_end = source.index("}  // namespace p2h_checker_impl")
        for start, end in ((interactor_start, interactor_end), (checker_start, checker_end)):
            body = source[start:end]
            self.assertNotIn("#include", body)

    def test_first_run_only_by_default(self) -> None:
        self.assertIn("constexpr unsigned kInteractiveMask = 1u;", _build())

    def test_mask_for_both_runs(self) -> None:
        self.assertIn(
            "constexpr unsigned kInteractiveMask = 3u;",
            _build(run_count=2, runs=frozenset({1, 2})),
        )

    def test_run_count_is_baked_in(self) -> None:
        self.assertIn("constexpr int kRunCount = 3;", _build(run_count=3, runs=frozenset({1})))

    def test_carries_multi_pass_protocol(self) -> None:
        source = _build()
        self.assertIn("nextpass.in", source)
        self.assertIn('std::getenv("HYDRO_MULTI_PASS")', source)
        # The original input must stay available to the last-pass checker.
        self.assertIn("kOrig", source)
        self.assertIn("kAns", source)
        # The embedded programs are replayed as child processes.
        flat = source.replace("\n", " ")
        self.assertIn("run_child(p2h_polygon_interactor_entry", flat)
        self.assertIn("run_child(p2h_polygon_checker_entry", flat)
        # The final interactive run must not forward its own "ok ..." line: it
        # would mask the embedded checker's verdict on stderr.
        self.assertIn("false, &interactor_errors", flat)
        self.assertIn("forward_last_line(interactor_errors);", source)
        self.assertIn("disableFinalizeGuard();", source)
        self.assertEqual(source.count("testlibFinalizeGuard.alive = true;"), 1)

    def test_has_no_interactive_pipe_machinery(self) -> None:
        # The whole point of the multi_pass default-type conversion: the
        # participant just uses stdin/stdout, no relay/poll/pipe plumbing.
        source = _build()
        self.assertNotIn("pipe(", source)
        self.assertNotIn("poll(", source)
        self.assertNotIn("relay_to_fd", source)

    def test_rejects_too_few_runs(self) -> None:
        with self.assertRaises(ValueError) as cm:
            _build(run_count=1)
        self.assertIn("at least 2 runs", str(cm.exception))

    def test_rejects_too_many_runs(self) -> None:
        # Hydro's problem config schema caps multi_pass at 20.
        with self.assertRaises(ValueError) as cm:
            _build(run_count=21)
        self.assertIn("at most 20 passes", str(cm.exception))

    def test_rejects_empty_interactive_runs(self) -> None:
        with self.assertRaises(ValueError) as cm:
            _build(run_count=2, runs=frozenset())
        self.assertIn("at least one interactive run", str(cm.exception))

    def test_rejects_out_of_range_runs(self) -> None:
        with self.assertRaises(ValueError) as cm:
            _build(run_count=2, runs=frozenset({3}))
        self.assertIn("do not fit", str(cm.exception))

    def test_crlf_source_is_normalized(self) -> None:
        source = run_twice.build_checker_source(
            interactor_source=INTERACTOR.replace("\n", "\r\n"),
            checker_source=CHECKER.replace("\n", "\r\n"),
            run_count=2,
            interactor_runs=frozenset({1}),
        )
        self.assertNotIn("\r", source)

    def test_checker_template_is_shared_by_all_problems(self) -> None:
        other_interactor = (
            '#include "testlib.h"\n#include <map>\n'
            "int main(int argc, char* argv[]) { registerInteraction(argc, argv); quitf(_ok, \"x\"); }\n"
        )
        other_checker = (
            '#include "testlib.h"\n'
            "int main(int argc, char* argv[]) { registerTestlibCmd(argc, argv); quitf(_ok, \"y\"); }\n"
        )
        first = _build()
        second = run_twice.build_checker_source(
            interactor_source=other_interactor,
            checker_source=other_checker,
            run_count=3,
            interactor_runs=frozenset({1, 3}),
        )

        def skeleton(source: str, interactor: str, checker: str) -> str:
            _, interactor_body = run_twice._split_source(interactor)
            _, checker_body = run_twice._split_source(checker)
            source = source.replace(interactor_body, "<INTERACTOR>")
            source = source.replace(checker_body, "<CHECKER>")
            source = re.sub(r'^#include (?!\"testlib\.h\").*\n?', "", source, flags=re.M)
            source = re.sub(r"^constexpr int kRunCount = \d+;$", "constexpr int kRunCount = N;", source, flags=re.M)
            source = re.sub(
                r"^constexpr unsigned kInteractiveMask = \d+u;$",
                "constexpr unsigned kInteractiveMask = MASK;",
                source,
                flags=re.M,
            )
            return source

        self.assertEqual(
            skeleton(first, INTERACTOR, CHECKER),
            skeleton(second, other_interactor, other_checker),
        )


class TestAnswerBundle(unittest.TestCase):
    def test_bundle_layout(self) -> None:
        bundle = run_twice.answer_bundle(b"3 1\n1\n0\n", b"1\n0\n")
        self.assertEqual(bundle[:8], (8).to_bytes(8, "little"))
        self.assertEqual(bundle[8:16], b"3 1\n1\n0\n")
        self.assertEqual(bundle[16:], b"1\n0\n")

    def test_empty_input(self) -> None:
        bundle = run_twice.answer_bundle(b"", b"answer")
        self.assertEqual(bundle, (0).to_bytes(8, "little") + b"answer")


class TestCheckerLanguage(unittest.TestCase):
    def test_declared_cpp_standards(self) -> None:
        self.assertEqual(
            run_twice.checker_lang("cpp.gcc14-64-msys2-g++23", "cpp.g++17"),
            "cc.cc20o2",
        )
        self.assertEqual(run_twice.checker_lang("cpp.g++17"), "cc.cc17o2")
        self.assertEqual(run_twice.checker_lang("cpp.g++14"), "cc.cc14o2")

    def test_unknown_cpp_defaults_to_optimised_cpp14(self) -> None:
        self.assertEqual(run_twice.checker_lang(None, None), "cc.cc14o2")
        self.assertEqual(run_twice.checker_lang("cpp"), "cc.cc14o2")

    def test_non_cpp_source_is_rejected(self) -> None:
        with self.assertRaises(ValueError) as cm:
            run_twice.checker_lang("java.8")
        self.assertIn("non-C++", str(cm.exception))

    def test_filename_encodes_language_for_hydro(self) -> None:
        # compileLocalFile tries suffixes from the right: ``cc17o2`` is unknown,
        # ``cc.cc17o2`` is known -- the same trick as Hydro's official example
        # (``manager.cc.cc17o2``).
        self.assertEqual(run_twice.checker_filename("cc.cc17o2"), "p2h_checker.cc.cc17o2")
        self.assertEqual(run_twice.checker_filename("cc"), "p2h_checker.cc")
        with self.assertRaises(ValueError):
            run_twice.checker_filename("py3")


if __name__ == "__main__":
    unittest.main()
