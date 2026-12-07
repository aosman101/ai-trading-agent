from __future__ import annotations

import pandas as pd


def classify_market_regime(history: pd.DataFrame) -> str:
    """Label the latest bar as bull/bear/range and high/low volatility."""
    if history.empty:
        return "range_low_vol"

    latest = history.iloc[-1]
    recent = history.tail(60)

    trend_strength = float(latest.get("trend_strength", 0.0) or 0.0)
    close_price = float(latest.get("close", 0.0) or 0.0)
    ema_50 = float(latest.get("ema_50", close_price) or close_price or 1.0)
    current_vol = float(latest.get("realized_vol_20", 0.0) or 0.0)
    current_width = float(latest.get("bb_width", 0.0) or 0.0)

    vol_clean = recent.get("realized_vol_20")
    vol_clean = vol_clean.dropna() if vol_clean is not None else None
    width_clean = recent.get("bb_width")
    width_clean = width_clean.dropna() if width_clean is not None else None
    vol_baseline = float(vol_clean.median()) if vol_clean is not None and not vol_clean.empty else max(current_vol, 1e-6)
    width_baseline = float(width_clean.median()) if width_clean is not None and not width_clean.empty else max(current_width, 1e-6)

    if trend_strength >= 0.02 and close_price >= ema_50:
        trend_label = "bull_trend"
    elif trend_strength <= -0.02 and close_price <= ema_50:
        trend_label = "bear_trend"
    else:
        trend_label = "range"

    is_high_vol = (
        current_vol > max(vol_baseline * 1.1, vol_baseline + 1e-6)
        or current_width > max(width_baseline * 1.1, width_baseline + 1e-6)
    )
    vol_label = "high_vol" if is_high_vol else "low_vol"
    return f"{trend_label}_{vol_label}"
