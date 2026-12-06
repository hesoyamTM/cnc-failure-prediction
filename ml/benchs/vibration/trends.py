import numpy as np
from scipy import stats

from benchs.vibration.evaluation import Table


def monotone_trends(table: Table, limit: int = 12) -> list[dict[str, object]]:
    trends = []
    for column, name in enumerate(table.names):
        values = table.x[:, column]
        medians = [float(np.median(values[table.stage == s])) for s in range(3)]
        steps = np.sign(np.diff(medians))
        rho = float(stats.spearmanr(table.stage, values).statistic)
        trends.append(
            {
                "feature": name,
                "spearman_rho": round(rho, 3),
                "monotone": bool(steps[0] == steps[1] != 0),
                "median_new_medium_limit": [round(m, 4) for m in medians],
            }
        )
    trends.sort(key=lambda t: (not t["monotone"], -abs(float(t["spearman_rho"]))))  # type: ignore[arg-type]
    return trends[:limit]
