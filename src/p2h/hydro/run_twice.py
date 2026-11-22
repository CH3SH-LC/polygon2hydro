"""Generate the Hydro checker that judges a Polygon run-twice problem.

Hydro's native representation of a sequential multi-run problem is the
``multi_pass`` option of the ``default`` type: the judge runs the participant
once per pass, then runs a testlib checker after every pass.  The checker sees
the current pass input (``inf``), the participant output (``ouf``) and the case
answer (``ans``); if it returns ``ok`` and writes ``nextpass.in``, Hydro feeds
that file to the next pass.

A converted run-twice problem therefore is:

    type: default
    checker_type: testlib
    checker: p2h_checker.cc.<lang>
    multi_pass: <run-count>

The generated checker embeds the problem's own Polygon interactor and checker
and replays them offline:

* an interactive run is replayed by starting the embedded interactor with the
  pass input as ``inf``, the participant output file as ``ouf`` (stdin) and a
  ``tout`` file.  The interactor validates the output exactly as Polygon does;
  its ``tout`` becomes the next pass input;
* a plain run simply forwards the participant output as the next pass input;
* on the last pass the original Polygon checker judges
  ``<original input> <last output channel> <expected answer>``.

The original test input and the expected answer are carried inside the case
``.out`` file as a small bundle (8-byte little-endian input length + input +
answer).  Hydro passes the case answer to the checker on every pass, so the
original input stays hidden from the participant while the final checker gets
exactly what Polygon would give it.

The generated checker is named ``p2h_checker.cc.<lang>``: Hydro derives the
compile language from the filename suffix chain (``.cc.cc17o2`` ->
``cc.cc17o2``), the same convention the official Hydro communication example
uses for its manager source.
"""

from __future__ import annotations

import re


CHECKER_BASENAME = "p2h_checker"

INTERACTOR_ENTRY = "p2h_polygon_interactor_entry"
CHECKER_ENTRY = "p2h_polygon_checker_entry"

BUNDLE_LENGTH_BYTES = 8

#: Hydro's problem-config schema caps ``multi_pass`` at 20.
_MAX_MULTI_PASS = 20

_INCLUDE_RE = re.compile(r"^\s*#\s*include\b")


def answer_bundle(input_data: bytes, expected_output: bytes) -> bytes:
    """Pack the original test input and the expected answer into the ``.out``.

    Hydro only gives the checker one answer file per pass, but the embedded
    Polygon checker needs the original test input.  Bundling both keeps the
    input hidden from the participant (``.out`` never reaches them).
    """
    if len(input_data) >= 1 << 63:
        raise ValueError("run-twice test input is too large to bundle")
    return len(input_data).to_bytes(BUNDLE_LENGTH_BYTES, "little") + input_data + expected_output


def _polygon_cpp_language(source_type: str) -> tuple[int, str]:
    """Map a Polygon source type to (standard rank, Hydro language id).

    The generated checker embeds the problem's interactor and checker in one
    translation unit, so it has to be compiled with a standard new enough for
    both, and with optimisations: Hydro's stock ``cc`` has no ``-O2`` while
    run-twice checkers can be CPU heavy.  Stock Hydro ships the ``cc.ccXXo2``
    variants, so no judge configuration is needed.
    """
    lowered = source_type.strip().lower()
    if not lowered:
        return (1, "cc.cc14o2")
    if not any(token in lowered for token in ("c++", "g++", "cpp", "gcc")):
        raise ValueError(
            f"run-twice problem has a non-C++ interactor/checker source type "
            f"{source_type!r}; only C++ sources can be embedded in the Hydro checker"
        )
    if "g++23" in lowered or "g++20" in lowered or "++23" in lowered or "++20" in lowered:
        return (4, "cc.cc20o2")
    if "g++17" in lowered or "++17" in lowered:
        return (3, "cc.cc17o2")
    if "g++14" in lowered or "++14" in lowered:
        return (2, "cc.cc14o2")
    if "g++11" in lowered or "++11" in lowered:
        return (1, "cc.cc11o2")
    if "g++98" in lowered or "++98" in lowered:
        return (0, "cc.cc98o2")
    return (2, "cc.cc14o2")


def checker_lang(*source_types: str | None) -> str:
    """Pick the Hydro language for the generated checker."""
    ranked = [
        _polygon_cpp_language(source_type)
        for source_type in source_types
        if source_type is not None
    ]
    if not ranked:
        return "cc.cc14o2"
    return max(ranked)[1]


def checker_filename(lang: str) -> str:
    """Filename that makes Hydro detect ``lang`` from the suffix chain.

    ``compileLocalFile`` tries suffixes from the right: for
    ``p2h_checker.cc.cc17o2`` it first looks up ``cc17o2`` (unknown), then
    ``cc.cc17o2`` (known).
    """
    if lang == "cc":
        return f"{CHECKER_BASENAME}.cc"
    if lang.startswith("cc."):
        return f"{CHECKER_BASENAME}.cc.{lang[3:]}"
    raise ValueError(f"unsupported run-twice checker language: {lang!r}")


def build_checker_source(
    *,
    interactor_source: str,
    checker_source: str,
    run_count: int,
    interactor_runs: frozenset[int] | set[int],
) -> str:
    """Compose the single C++ file Hydro compiles as the checker."""
    if run_count < 2:
        raise ValueError(f"run-twice checker needs at least 2 runs, got {run_count}")
    if run_count > _MAX_MULTI_PASS:
        raise ValueError(
            f"run-twice checker supports at most {_MAX_MULTI_PASS} passes, got {run_count}"
        )
    runs = sorted(set(interactor_runs))
    if not runs:
        raise ValueError("run-twice checker needs at least one interactive run")
    if runs[0] < 1 or runs[-1] > run_count:
        raise ValueError(f"interactive runs {runs} do not fit into {run_count} run(s)")

    mask = 0
    for run in runs:
        mask |= 1 << (run - 1)

    interactor_includes, interactor_body = _split_source(interactor_source)
    checker_includes, checker_body = _split_source(checker_source)

    parts: list[str] = [
        _HEADER,
        '#include "testlib.h"',
        *_unique(interactor_includes + checker_includes),
        "",
        "namespace p2h_interactor_impl {",
        f"#define main {INTERACTOR_ENTRY}",
        interactor_body,
        "#undef main",
        "}  // namespace p2h_interactor_impl",
        "",
        "namespace p2h_checker_impl {",
        f"#define main {CHECKER_ENTRY}",
        checker_body,
        "#undef main",
        "}  // namespace p2h_checker_impl",
        "",
        f"using p2h_interactor_impl::{INTERACTOR_ENTRY};",
        f"using p2h_checker_impl::{CHECKER_ENTRY};",
        "",
    ]
    checker = (
        _CHECKER.replace("P2H_RUN_COUNT", str(run_count))
        .replace("P2H_INTERACTIVE_MASK", f"{mask}u")
        .replace("P2H_INTERACTOR_ENTRY", INTERACTOR_ENTRY)
        .replace("P2H_CHECKER_ENTRY", CHECKER_ENTRY)
    )
    parts.append(checker)
    return _dedupe_includes("\n".join(parts)).rstrip() + "\n"


def _dedupe_includes(source: str) -> str:
    """Drop duplicate ``#include`` lines (our template and the sources share some)."""
    seen: set[str] = set()
    lines: list[str] = []
    for line in source.split("\n"):
        stripped = line.strip()
        if stripped.startswith("#include"):
            if stripped in seen:
                continue
            seen.add(stripped)
        lines.append(line)
    return "\n".join(lines)


def _split_source(source: str) -> tuple[list[str], str]:
    """Hoist ``#include`` lines so the rest can live inside a namespace."""
    text = source.replace("\r\n", "\n").replace("\r", "\n")
    includes: list[str] = []
    body: list[str] = []
    for line in text.split("\n"):
        if _INCLUDE_RE.match(line):
            includes.append(line.strip())
        else:
            body.append(line)
    return includes, _compact_body("\n".join(body).strip())


def _compact_body(body: str) -> str:
    """Drop blank lines and trailing spaces to keep the generated checker small.

    Sources containing raw string literals are left untouched: a blank line
    could be part of the literal.
    """
    if 'R"' in body:
        return body
    lines = [line.rstrip() for line in body.split("\n")]
    return "\n".join(line for line in lines if line.strip())


def _unique(lines: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for line in lines:
        if line in seen:
            continue
        seen.add(line)
        result.append(line)
    return result


_HEADER = """\
// Generated by polygon2hydro. Do not edit.
//
// This file is the Hydro checker for a Polygon run-twice ("communication")
// problem.  Hydro's multi_pass mode runs it once per pass; it replays the
// problem's own interactor/checker and writes nextpass.in for the next run.
// See src/p2h/hydro/run_twice.py for the full description."""


_CHECKER = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

namespace p2h_checker_impl {

constexpr int kRunCount = P2H_RUN_COUNT;
constexpr unsigned kInteractiveMask = P2H_INTERACTIVE_MASK;

constexpr const char* kOrig = ".p2h_in";
constexpr const char* kAns = ".p2h_ans";
constexpr const char* kNext = "nextpass.in";
constexpr const char* kChan = ".p2h_out";
constexpr const char* kErr = ".p2h_err";

[[noreturn]] void fail(const char* message) {
    std::fprintf(stderr, "FAIL p2h checker: %s\n", message);
    std::_Exit(3);
}

std::string read_file(const char* path) {
    std::FILE* file = std::fopen(path, "rb");
    if (file == nullptr) fail("cannot open file");
    std::string data;
    char buffer[65536];
    size_t count = 0;
    while ((count = std::fread(buffer, 1, sizeof buffer, file)) > 0) {
        data.append(buffer, count);
    }
    std::fclose(file);
    return data;
}

void write_file(const char* path, const std::string& data) {
    std::FILE* file = std::fopen(path, "wb");
    if (file == nullptr) fail("cannot write file");
    bool ok = std::fwrite(data.data(), 1, data.size(), file) == data.size();
    ok = std::fclose(file) == 0 && ok;
    if (!ok) fail("cannot write file");
}

void copy_file(const char* from, const char* to) { write_file(to, read_file(from)); }

void redirect(int fd, int target) {
    if (dup2(fd, target) < 0) std::_Exit(101);
    close(fd);
}

void open_redirect(const char* path, int flags, int target) {
    int fd = open(path, flags, 0644);
    if (fd < 0) std::_Exit(101);
    redirect(fd, target);
}

// Run one embedded Polygon program; stdin from a file, stdout discarded,
// stderr captured and forwarded so Hydro reads its testlib verdict.
void forward_last_line(const std::string& errors) {
    // Only the last non-empty line is a testlib verdict; earlier lines could be
    // debug output and must not hide it (Hydro parses the start of stderr).
    const std::size_t end = errors.find_last_not_of("\n\r \t");
    if (end == std::string::npos) return;
    std::size_t begin = errors.rfind('\n', end);
    begin = (begin == std::string::npos) ? 0 : begin + 1;
    std::fwrite(errors.data() + begin, 1, end - begin + 1, stderr);
    std::fputc('\n', stderr);
    std::fflush(stderr);
}

int run_child(
    int (*entry)(int, char**),
    const std::vector<std::string>& args,
    const char* stdin_path,
    bool forward,
    std::string* captured
) {
    std::fflush(stdout);
    std::fflush(stderr);
    pid_t pid = fork();
    if (pid < 0) fail("fork failed");
    if (pid == 0) {
        open_redirect(stdin_path, O_RDONLY, 0);
        open_redirect("/dev/null", O_WRONLY, 1);
        open_redirect(kErr, O_WRONLY | O_CREAT | O_TRUNC, 2);
        testlibFinalizeGuard.alive = true;
        std::vector<char*> argv;
        argv.reserve(args.size() + 1);
        for (const std::string& value : args) argv.push_back(const_cast<char*>(value.c_str()));
        argv.push_back(nullptr);
        std::_Exit(entry(static_cast<int>(args.size()), argv.data()));
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
    }
    std::string errors;
    std::FILE* file = std::fopen(kErr, "rb");
    if (file != nullptr) {
        char buffer[65536];
        size_t count = 0;
        while ((count = std::fread(buffer, 1, sizeof buffer, file)) > 0) errors.append(buffer, count);
        std::fclose(file);
    }
    if (captured != nullptr) *captured = errors;
    if (forward) forward_last_line(errors);
    if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

int run(int argc, char** argv) {
    // This process is not a testlib program; only the embedded children register.
    disableFinalizeGuard();
    if (argc < 4) fail("expected input, participant output and answer paths");

    const std::string bundle = read_file(argv[3]);
    if (bundle.size() < 8) fail("malformed answer bundle");
    std::uint64_t input_length = 0;
    for (int i = 7; i >= 0; --i) {
        input_length = (input_length << 8) | static_cast<unsigned char>(bundle[static_cast<size_t>(i)]);
    }
    if (input_length > bundle.size() - 8) fail("malformed answer bundle");
    write_file(kOrig, bundle.substr(8, static_cast<size_t>(input_length)));
    write_file(kAns, bundle.substr(8 + static_cast<size_t>(input_length)));

    const char* pass_env = std::getenv("HYDRO_MULTI_PASS");
    int pass = (pass_env != nullptr && *pass_env != '\0') ? std::atoi(pass_env) : 1;
    if (pass < 1) pass = 1;
    const bool final_pass = pass >= kRunCount;
    const bool interactive = ((kInteractiveMask >> (pass - 1)) & 1u) != 0;

    if (!final_pass) {
        if (interactive) {
            int code = run_child(P2H_INTERACTOR_ENTRY, {argv[0], argv[1], kNext, kAns}, argv[2], true, nullptr);
            if (code != 0) return 0;
        } else {
            copy_file(argv[2], kNext);
        }
        std::fprintf(stderr, "ok p2h checker: pass %d finished\n", pass);
        std::fflush(stderr);
        return 0;
    }

    const char* channel = argv[2];
    if (interactive) {
        // The final interactive run also produces the output channel, but its
        // own stderr may start with "ok ..." and would hide the checker verdict.
        // Forward it only when the interactor fails; otherwise keep it silent.
        std::string interactor_errors;
        int code = run_child(
            P2H_INTERACTOR_ENTRY, {argv[0], argv[1], kChan, kAns}, argv[2], false, &interactor_errors
        );
        if (code != 0) {
            forward_last_line(interactor_errors);
            return 0;
        }
        channel = kChan;
    }
    run_child(P2H_CHECKER_ENTRY, {argv[0], kOrig, channel, kAns}, "/dev/null", true, nullptr);
    return 0;
}

}  // namespace p2h_checker_impl

int main(int argc, char** argv) {
    return p2h_checker_impl::run(argc, argv);
}
"""
