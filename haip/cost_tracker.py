from collections import defaultdict


class CostTracker:
    def __init__(self):
        self._by_model: dict[str, float] = defaultdict(float)
        self._counts: dict[str, int] = defaultdict(int)

    def record(self, model: str, cost_usd: float) -> None:
        self._by_model[model] += cost_usd
        self._counts[model] += 1

    def summary(self) -> dict:
        total = sum(self._by_model.values())
        local_cost = self._by_model.get("local", 0.0)
        cloud_total = total - local_cost
        local_calls = self._counts.get("local", 0)
        all_calls = sum(self._counts.values())
        local_pct = round(local_calls / all_calls * 100) if all_calls else 0

        # Estimate savings: what cloud_full would have cost for local queries
        full_rate = 0.00125
        avg_tokens = 500
        savings = local_calls * avg_tokens / 1000 * full_rate

        return {
            "total_usd": round(total, 4),
            "local_pct": local_pct,
            "by_model": {k: round(v, 4) for k, v in self._by_model.items()},
            "estimated_savings_usd": round(savings, 4),
            "total_calls": all_calls,
        }
