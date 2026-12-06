from datetime import datetime, timedelta, timezone

SPLIT_AT = datetime(2026, 11, 19, tzinfo=timezone(timedelta(hours=3)))
HORIZON = timedelta(hours=24)
DAY_AHEAD_FOLDS = tuple(SPLIT_AT - timedelta(days=7 * n) for n in (3, 2, 1, 0))
