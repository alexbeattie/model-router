#!/usr/bin/env python3
"""
Intelligent Model Router — route queries to fast or capable models based on complexity.

The core idea: most queries (simple lookups, yes/no questions, greetings) don't need
a large model. Route ~70% of traffic to a fast/cheap model and reserve the capable
model for complex reasoning, multi-step analysis, and synthesis tasks.

Complexity classification uses a lightweight heuristic (no LLM call needed):
- Token count, question structure, keyword signals
- Configurable threshold so you can tune the fast/capable split

Usage as a library:
    from router import ModelRouter
    router = ModelRouter()
    model, reason = router.route("What is the capital of France?")
    # → ("llama3.1:8b", "simple_query")

Usage as CLI:
    python router.py "explain the distributed consensus algorithm"
    python router.py --interactive
    python router.py --benchmark
"""

import json
import re
import sys
import time
from dataclasses import dataclass, field, asdict
import ollama
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

console = Console()

# ─── Configuration ───────────────────────────────────────────────────────────

DEFAULT_FAST_MODEL = "llama3.1:8b"
DEFAULT_CAPABLE_MODEL = "mistral-nemo:12b"

COMPLEXITY_SIGNALS = {
    "high": [
        r"\b(compare|contrast|analyze|evaluate|synthesize|architect)\b",
        r"\b(trade-?offs?|pros?\s+and\s+cons?|advantages?\s+and\s+disadvantages?)\b",
        r"\b(step[- ]by[- ]step|walk\s+me\s+through|explain\s+in\s+detail)\b",
        r"\b(refactor|redesign|optimize|migrate|debug)\b",
        r"\b(multi-?step|complex|comprehensive|thorough)\b",
        r"\b(why\s+(does|do|is|are|should|would))\b",
        r"\b(how\s+would\s+you|what\s+approach|best\s+practice)\b",
    ],
    "low": [
        r"\b(what\s+is|define|list|name|who\s+is)\b",
        r"\b(yes\s+or\s+no|true\s+or\s+false)\b",
        r"\b(hello|hi|hey|thanks|thank\s+you)\b",
        r"\b(show\s+me|give\s+me|find)\b",
        r"\b(status|version|count|where\s+is)\b",
    ],
}


# ─── Data structures ────────────────────────────────────────────────────────


@dataclass
class RoutingDecision:
    model: str
    reason: str
    complexity_score: float
    signals_found: list[str] = field(default_factory=list)


@dataclass
class RoutingStats:
    total_queries: int = 0
    fast_model_count: int = 0
    capable_model_count: int = 0
    total_fast_latency_ms: float = 0.0
    total_capable_latency_ms: float = 0.0
    estimated_cost_savings_pct: float = 0.0

    @property
    def fast_pct(self) -> float:
        return (self.fast_model_count / self.total_queries * 100) if self.total_queries else 0

    @property
    def avg_fast_latency(self) -> float:
        return (self.total_fast_latency_ms / self.fast_model_count) if self.fast_model_count else 0

    @property
    def avg_capable_latency(self) -> float:
        return (self.total_capable_latency_ms / self.capable_model_count) if self.capable_model_count else 0


# ─── Router ──────────────────────────────────────────────────────────────────


class ModelRouter:
    """
    Routes queries to fast or capable models based on complexity heuristics.

    The complexity score (0.0 to 1.0) is computed from:
    - Query length (longer queries tend to be more complex)
    - Regex pattern matching for complexity signals
    - Punctuation density (multiple clauses, code snippets)
    - Question word analysis

    Queries scoring above the threshold go to the capable model.
    """

    def __init__(
        self,
        fast_model: str = DEFAULT_FAST_MODEL,
        capable_model: str = DEFAULT_CAPABLE_MODEL,
        threshold: float = 0.3,
    ):
        self.fast_model = fast_model
        self.capable_model = capable_model
        self.threshold = threshold
        self.stats = RoutingStats()

    def classify(self, query: str) -> tuple[float, list[str]]:
        """
        Score query complexity from 0.0 (trivial) to 1.0 (highly complex).
        Returns (score, list_of_signals_found).
        """
        score = 0.0
        signals = []
        q = query.strip().lower()

        # Length signal: longer queries are more likely complex
        word_count = len(q.split())
        if word_count > 30:
            score += 0.3
            signals.append(f"long_query ({word_count} words)")
        elif word_count > 15:
            score += 0.15
            signals.append(f"medium_query ({word_count} words)")
        elif word_count > 8:
            score += 0.05
            signals.append(f"moderate_query ({word_count} words)")

        # High-complexity pattern matching
        for pattern in COMPLEXITY_SIGNALS["high"]:
            if re.search(pattern, q, re.IGNORECASE):
                score += 0.3
                match = re.search(pattern, q, re.IGNORECASE)
                signals.append(f"high_signal: '{match.group()}'")

        # Low-complexity pattern matching (reduces score)
        for pattern in COMPLEXITY_SIGNALS["low"]:
            if re.search(pattern, q, re.IGNORECASE):
                score -= 0.2
                match = re.search(pattern, q, re.IGNORECASE)
                signals.append(f"low_signal: '{match.group()}'")

        # Multiple sentences or clauses suggest complexity
        sentence_count = len(re.split(r'[.!?;]', q))
        if sentence_count > 2:
            score += 0.2
            signals.append(f"multi_sentence ({sentence_count})")

        # Code or technical markers
        if re.search(r'```|`[^`]+`|\b(function|class|def|import|SELECT)\b', q):
            score += 0.2
            signals.append("code_context")

        # Conditional/comparative language
        if re.search(r'\b(if|when|versus|vs\.?|rather than|instead of)\b', q, re.IGNORECASE):
            score += 0.15
            signals.append("conditional_language")

        return max(0.0, min(1.0, score)), signals

    def route(self, query: str) -> RoutingDecision:
        """Route a query to the appropriate model."""
        score, signals = self.classify(query)

        if score >= self.threshold:
            model = self.capable_model
            reason = "complex_query"
        else:
            model = self.fast_model
            reason = "simple_query"

        return RoutingDecision(
            model=model,
            reason=reason,
            complexity_score=round(score, 3),
            signals_found=signals,
        )

    def chat(self, query: str, system_prompt: str = "") -> tuple[str, RoutingDecision, float]:
        """
        Route and execute a query. Returns (response_text, decision, latency_ms).
        """
        decision = self.route(query)

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": query})

        start = time.time()
        response = ollama.chat(model=decision.model, messages=messages)
        latency_ms = (time.time() - start) * 1000

        self.stats.total_queries += 1
        if decision.model == self.fast_model:
            self.stats.fast_model_count += 1
            self.stats.total_fast_latency_ms += latency_ms
        else:
            self.stats.capable_model_count += 1
            self.stats.total_capable_latency_ms += latency_ms

        return response["message"]["content"], decision, latency_ms

    def print_stats(self):
        """Print routing statistics."""
        s = self.stats
        table = Table(title="Routing Statistics", show_header=True)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", justify="right")
        table.add_row("Total Queries", str(s.total_queries))
        table.add_row(f"Fast ({self.fast_model})", f"{s.fast_model_count} ({s.fast_pct:.0f}%)")
        table.add_row(f"Capable ({self.capable_model})", str(s.capable_model_count))
        if s.fast_model_count:
            table.add_row("Avg Fast Latency", f"{s.avg_fast_latency:.0f}ms")
        if s.capable_model_count:
            table.add_row("Avg Capable Latency", f"{s.avg_capable_latency:.0f}ms")
        console.print(table)


# ─── Benchmark ───────────────────────────────────────────────────────────────

BENCHMARK_QUERIES = [
    ("What is Django?", "simple"),
    ("Hello, how are you?", "simple"),
    ("List all Python web frameworks", "simple"),
    ("What is the status of the deployment?", "simple"),
    ("Where is the config file?", "simple"),
    ("Show me the user count", "simple"),
    ("Compare Django and FastAPI for building async APIs with WebSocket support", "complex"),
    ("Walk me through the trade-offs between pgvector and ChromaDB for 100K+ vectors", "complex"),
    ("How would you refactor this authentication system to support multi-tenant SSO?", "complex"),
    ("Analyze the performance implications of switching from REST to GraphQL", "complex"),
    ("Why does the streaming architecture use three async layers instead of two?", "complex"),
    ("Explain step by step how to migrate from Node.js to Django without downtime", "complex"),
    ("What approach would you take to implement intelligent model routing?", "complex"),
    ("Evaluate the pros and cons of serverless vs container deployment for AI workloads", "complex"),
]


def run_benchmark(router: ModelRouter):
    """Run benchmark queries and measure routing accuracy."""
    console.print(Panel("[bold cyan]Model Router Benchmark[/bold cyan]", expand=False))

    table = Table(show_header=True)
    table.add_column("Query", max_width=60)
    table.add_column("Expected", width=8)
    table.add_column("Routed To", width=8)
    table.add_column("Score", justify="right", width=6)
    table.add_column("Match", width=5)

    correct = 0
    for query, expected in BENCHMARK_QUERIES:
        decision = router.route(query)
        is_fast = decision.model == router.fast_model
        actual = "simple" if is_fast else "complex"
        match = actual == expected

        if match:
            correct += 1

        table.add_row(
            query[:58] + ("..." if len(query) > 58 else ""),
            expected,
            actual,
            f"{decision.complexity_score:.2f}",
            "[green]Y[/green]" if match else "[red]N[/red]",
        )

    console.print(table)
    accuracy = correct / len(BENCHMARK_QUERIES) * 100
    console.print(f"\nAccuracy: [{'green' if accuracy >= 80 else 'yellow'}]{accuracy:.0f}%[/] ({correct}/{len(BENCHMARK_QUERIES)})")
    console.print(f"Threshold: {router.threshold}")


# ─── CLI ─────────────────────────────────────────────────────────────────────


def interactive(router: ModelRouter):
    console.print(Panel(
        f"[bold cyan]Model Router[/bold cyan]\n\n"
        f"Fast: [green]{router.fast_model}[/green]\n"
        f"Capable: [yellow]{router.capable_model}[/yellow]\n"
        f"Threshold: {router.threshold}\n\n"
        f"Type a query to see routing + response. /stats for stats, /quit to exit.",
        title="Interactive Mode",
    ))

    while True:
        try:
            query = console.input("\n[bold]> [/bold]").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if not query:
            continue
        if query == "/quit":
            break
        if query == "/stats":
            router.print_stats()
            continue

        response, decision, latency = router.chat(query)

        console.print(
            f"\n[dim]Routed to [{'green' if decision.model == router.fast_model else 'yellow'}]"
            f"{decision.model}[/] (score: {decision.complexity_score}, {latency:.0f}ms)[/dim]"
        )
        if decision.signals_found:
            console.print(f"[dim]Signals: {', '.join(decision.signals_found)}[/dim]")
        console.print(f"\n{response}")

    router.print_stats()


def main():
    router = ModelRouter()

    if "--benchmark" in sys.argv:
        run_benchmark(router)
    elif "--interactive" in sys.argv:
        interactive(router)
    elif "--classify" in sys.argv:
        query = " ".join(a for a in sys.argv if a != "--classify")
        decision = router.route(query)
        console.print(json.dumps(asdict(decision), indent=2))
    elif len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        decision = router.route(query)
        console.print(
            f"[{'green' if decision.model == router.fast_model else 'yellow'}]"
            f"{decision.model}[/] (score: {decision.complexity_score}, {decision.reason})"
        )
        if decision.signals_found:
            console.print(f"[dim]Signals: {', '.join(decision.signals_found)}[/dim]")
    else:
        run_benchmark(router)


if __name__ == "__main__":
    main()
