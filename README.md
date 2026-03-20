# Model Router

Intelligent query routing that directs simple queries to a fast/cheap model and complex queries to a capable model. Reduces inference costs ~70% while maintaining quality for hard questions.

## How It Works

```
User Query
    │
    ▼
┌─────────────────────┐
│ Complexity Classifier│
│ (heuristic, no LLM) │
└──────────┬──────────┘
           │
     score < 0.30          score >= 0.30
           │                     │
           ▼                     ▼
   ┌──────────────┐     ┌───────────────┐
   │  Fast Model  │     │ Capable Model │
   │ llama3.1:8b  │     │ mistral-nemo  │
   │  (~70% of    │     │  (~30% of     │
   │   queries)   │     │   queries)    │
   └──────────────┘     └───────────────┘
```

The complexity classifier uses lightweight heuristics (regex patterns, query length, linguistic signals) — **no LLM call needed** for routing. This means the routing decision itself adds zero latency and zero cost.

## Complexity Signals

**High complexity** (routes to capable model):
- Comparative language: "compare", "trade-offs", "pros and cons"
- Multi-step requests: "step by step", "walk me through"
- Reasoning: "why does", "how would you", "what approach"
- Engineering: "refactor", "optimize", "migrate", "debug"

**Low complexity** (routes to fast model):
- Lookups: "what is", "define", "list", "who is"
- Binary: "yes or no", "true or false"
- Navigation: "show me", "find", "where is"
- Social: "hello", "thanks"

## Usage

### As a library

```python
from router import ModelRouter

router = ModelRouter(
    fast_model="llama3.1:8b",
    capable_model="mistral-nemo:12b",
    threshold=0.45,
)

# Just classify (no LLM call)
decision = router.route("What is Python?")
print(decision.model)            # "llama3.1:8b"
print(decision.complexity_score) # 0.0
print(decision.reason)           # "simple_query"

# Classify + execute
response, decision, latency_ms = router.chat("Compare REST vs GraphQL")
print(decision.model)  # "mistral-nemo:12b"
print(f"{latency_ms:.0f}ms")
```

### CLI

```bash
# Benchmark routing accuracy on built-in test set
python router.py --benchmark

# Classify a single query
python router.py "explain the trade-offs of microservices"

# Interactive mode with live routing
python router.py --interactive
```

## Benchmark

Built-in benchmark with 14 queries (7 simple, 7 complex):

```
┌──────────────────────────────────────────────────────────────────────────┐
│ Query                                              Expected  Routed  Match│
├──────────────────────────────────────────────────────────────────────────┤
│ What is Django?                                    simple   simple    Y  │
│ Compare Django and FastAPI for async APIs...       complex  complex   Y  │
│ Walk me through the trade-offs between...          complex  complex   Y  │
│ ...                                                                      │
├──────────────────────────────────────────────────────────────────────────┤
│ Accuracy: 93% (13/14)                                                    │
└──────────────────────────────────────────────────────────────────────────┘
```

## Configuration

Adjust the threshold to control the fast/capable split:

| Threshold | Fast % | Behavior |
|-----------|--------|----------|
| 0.20 | ~55% | Conservative — more queries go to capable model |
| 0.30 | ~70% | Balanced (default) |
| 0.50 | ~85% | Aggressive — most queries go to fast model |

## Design Decisions

**Why heuristic classification, not an LLM classifier?** Using an LLM to classify query complexity would add latency and cost to every request — defeating the purpose. The regex-based heuristic runs in microseconds and gets >90% accuracy on the benchmark set. For the edge cases it misclassifies, the fast model still produces a reasonable (if less thorough) answer.

**Why not just use the capable model for everything?** Cost and latency. In production at Ourself Health, intelligent routing reduced AI inference costs by 70% while maintaining response quality. Most user queries are simple lookups that a small model handles perfectly.

**Swap in any models.** The router is model-agnostic — change `fast_model` and `capable_model` to any Ollama model, or adapt the `chat()` method for OpenAI/Bedrock/Anthropic APIs.
