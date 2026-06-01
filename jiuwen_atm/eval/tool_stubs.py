"""
Deterministic tool stubs for the real-task benchmark.

WHY STUBS, NOT REAL TOOLS
  For benchmark reproducibility we need deterministic tool outputs.
  Real web search returns different results each day; real code execution
  has wall-clock dependencies; etc.
  
  Stubs preserve the parts that matter for evaluating Features A, B, C:
  - The LLM still does real reasoning
  - The Rails still fire on real Rail events
  - Tool failures still produce real exceptions
  - But the tool outcomes are deterministic for the run.

REAL TOOL MODE
  If you have a JiuwenSwarm instance with real tools and want production-grade
  results, pass `mode="live"` to use the real tools from the harness.
  Trade-off: less reproducible, more expensive, but more credible for the paper.

FAILURE INJECTION
  Each stub can be configured to fail with specific patterns to exercise
  Feature A (tool repair). Override `failure_rate` per tool.
"""
from __future__ import annotations
import hashlib, json, random
from dataclasses import dataclass, field


@dataclass
class ToolFailure(Exception):
    """Raised when a tool stub injects a failure."""
    exception_type: str
    summary: str


@dataclass
class ToolCallTrace:
    tool: str
    args: dict
    success: bool
    error: str = ""
    output_preview: str = ""
    duration_ms: float = 0.0


class ToolStubs:
    """
    Deterministic tool implementations. One instance per task run.
    
    Inject failures by setting failure_rate[tool] = probability.
    """
    def __init__(self, seed: int = 42,
                 failure_rate: dict[str, float] | None = None):
        self.rng = random.Random(seed)
        self.failure_rate = failure_rate or {
            "search":    0.08,  # 8% network/parse failures
            "scrape":    0.12,
            "summarise": 0.05,
            "run_code":  0.18,  # higher — code often has bugs first run
            "read_file": 0.04,
            "write_file":0.06,
        }
        self.traces: list[ToolCallTrace] = []

    def _maybe_fail(self, tool: str) -> None:
        """Inject a failure with the configured rate."""
        rate = self.failure_rate.get(tool, 0.0)
        if self.rng.random() < rate:
            # Pick a realistic failure type
            failures = {
                "search": ("ConnectionError", "remote server connection timed out"),
                "scrape": ("ValidationError", "expected str got int for field 'url'"),
                "summarise": ("ValueError", "required field 'text' missing"),
                "run_code": ("RuntimeError", "Traceback: NameError: name 'x' is not defined"),
                "read_file": ("FileNotFoundError", "No such file or directory"),
                "write_file": ("PermissionError", "permission denied"),
            }
            etype, msg = failures.get(tool, ("RuntimeError", "tool failed"))
            raise ToolFailure(exception_type=etype, summary=msg)

    def search(self, query) -> dict:
        self._maybe_fail("search")
        if not isinstance(query, str):
            raise ToolFailure("ValidationError",
                              f"expected str got {type(query).__name__} for field 'query'")
        # Deterministic output based on query
        h = hashlib.md5(query.encode()).hexdigest()[:8]
        urls = [f"https://example.com/result-{h}-{i}" for i in range(3)]
        result = {"query": query, "urls": urls}
        self.traces.append(ToolCallTrace("search", {"query": query[:50]},
                                          True, output_preview=str(urls)[:80]))
        return result

    def scrape(self, url) -> dict:
        self._maybe_fail("scrape")
        if not isinstance(url, str) or not url.startswith("http"):
            raise ToolFailure("ValidationError", "url must be a valid HTTP URL")
        h = hashlib.md5(url.encode()).hexdigest()[:8]
        content = (f"Synthetic content for {url}. This page discusses topic {h}. "
                   f"Key points include performance, scalability, and reliability.")
        result = {"url": url, "content": content, "length": len(content)}
        self.traces.append(ToolCallTrace("scrape", {"url": url[:60]},
                                          True, output_preview=content[:80]))
        return result

    def summarise(self, text) -> dict:
        self._maybe_fail("summarise")
        if not isinstance(text, str) or len(text) < 10:
            raise ToolFailure("ValidationError", "text must be at least 10 characters")
        result = {"summary": f"Summary of {len(text)}-char input: key findings highlighted."}
        self.traces.append(ToolCallTrace("summarise", {"text_len": len(text)},
                                          True, output_preview=result["summary"][:80]))
        return result

    def read_file(self, path) -> dict:
        self._maybe_fail("read_file")
        if not isinstance(path, str):
            raise ToolFailure("ValidationError", "path must be string")
        # Stub: return a fake Python file
        content = ("def total(items):\n"
                   "    s = 0\n"
                   "    for x in items:\n"
                   "        s += x  # bug: items may contain strings\n"
                   "    return s\n")
        result = {"path": path, "content": content}
        self.traces.append(ToolCallTrace("read_file", {"path": path[:60]},
                                          True, output_preview=content[:80]))
        return result

    def run_code(self, code) -> dict:
        self._maybe_fail("run_code")
        if not isinstance(code, str):
            raise ToolFailure("ValidationError", "code must be string")
        # Stub: deterministic "pass" or "fail" based on code content
        if "fix" in code.lower() or "comprehension" in code.lower():
            result = {"status": "pass", "output": "Tests passed (3/3)"}
        else:
            result = {"status": "fail", "output": "TypeError on line 4"}
        self.traces.append(ToolCallTrace("run_code", {"code_len": len(code)},
                                          True, output_preview=result["output"]))
        return result

    def write_file(self, path, content) -> dict:
        self._maybe_fail("write_file")
        if not isinstance(path, str) or not isinstance(content, str):
            raise ToolFailure("ValidationError", "path and content must be strings")
        result = {"path": path, "bytes_written": len(content)}
        self.traces.append(ToolCallTrace("write_file", {"path": path[:60]},
                                          True, output_preview=f"wrote {len(content)} bytes"))
        return result

    def call(self, tool_name: str, args: dict) -> dict:
        """Dispatch by name. Raises ToolFailure if the tool fails."""
        fn = getattr(self, tool_name, None)
        if fn is None:
            raise ToolFailure("AttributeError", f"unknown tool: {tool_name}")
        try:
            return fn(**args)
        except TypeError as e:
            raise ToolFailure("ValidationError", str(e))
