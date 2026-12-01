import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (10, 30, "int"),
    "trend_n": (20, 200, "int"),
    "k_gap": (0.5, 3.0, "float"),
    "hold_max": (5, 60, "int"),
    "stop_k": (0.5, 3.0, "float"),
}

_GAP_HOURS_THRESHOLD = 20.0  # separacion temporal minima (h) para considerar "reapertura semanal"


def _core(df, atr_n, trend_n, k_gap, hold_max, stop_k):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    # --- ATR causal (True Range con cierre previo) ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # --- Tendencia de fondo (media movil causal) ---
    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()

    # --- Deteccion de la barra de reapertura semanal (mayor hueco temporal) ---
    idx = pd.to_datetime(df.index).to_series(index=df.index)
    dt_hours = idx.diff().dt.total_seconds() / 3600.0
    is_reopen = (dt_hours > _GAP_HOURS_THRESHOLD).fillna(False)

    # --- Referencias del viernes (bar previa a la reapertura), todo causal ---
    friday_close = close.shift(1)
    friday_trend_ma = trend_ma.shift(1)
    atr_friday = atr.shift(1).replace(0, np.nan)

    # gap medido con el cierre de la propia barra de reapertura vs cierre del viernes
    gap = (close - friday_close) / atr_friday

    condition_gap = (gap <= -k_gap).fillna(False)
    condition_trend = (friday_close > friday_trend_ma).fillna(False)

    raw_signal = is_reopen & condition_gap & condition_trend

    # entrada en la apertura de la barra SIGUIENTE a la confirmacion (sin lookahead)
    entries = raw_signal.shift(1).fillna(False).astype(bool)

    # --- Anclas por operacion, propagadas hacia adelante desde la entrada ---
    grp = entries.astype(int).cumsum()
    bars_since_entry = df.groupby(grp).cumcount()
    bars_since_entry = pd.Series(bars_since_entry.values, index=df.index)
    has_ref = grp > 0

    friday_close_ref = friday_close.where(entries).ffill()
    atr_ref = atr_friday.where(entries).ffill()
    entry_price_ref = open_.where(entries).ffill()
    stop_level = entry_price_ref - stop_k * atr_ref

    close_recovered = (close >= friday_close_ref) & has_ref
    stop_hit = (close <= stop_level) & has_ref
    time_exit = (bars_since_entry >= hold_max) & has_ref

    exits = (close_recovered | stop_hit | time_exit).fillna(False).astype(bool)

    return {
        "atr": atr,
        "trend_ma": trend_ma,
        "gap": gap,
        "friday_close": friday_close,
        "friday_trend_ma": friday_trend_ma,
        "is_reopen": is_reopen.astype(float),
        "raw_signal": raw_signal.astype(float),
        "bars_since_entry": bars_since_entry.astype(float),
        "entry_price_ref": entry_price_ref,
        "stop_level": stop_level,
        "entries": entries,
        "exits": exits,
    }


def indicators(df, atr_n, trend_n, k_gap, hold_max, stop_k):
    c = _core(df, atr_n, trend_n, k_gap, hold_max, stop_k)
    return pd.DataFrame(
        {
            "atr": c["atr"],
            "trend_ma": c["trend_ma"],
            "gap": c["gap"],
            "friday_close": c["friday_close"],
            "friday_trend_ma": c["friday_trend_ma"],
            "is_reopen": c["is_reopen"],
            "raw_signal": c["raw_signal"],
            "bars_since_entry": c["bars_since_entry"],
            "entry_price_ref": c["entry_price_ref"],
            "stop_level": c["stop_level"],
        },
        index=df.index,
    )


def generate_signals(df, atr_n, trend_n, k_gap, hold_max, stop_k):
    c = _core(df, atr_n, trend_n, k_gap, hold_max, stop_k)
    entries = c["entries"].reindex(df.index).fillna(False).astype(bool)
    exits = c["exits"].reindex(df.index).fillna(False).astype(bool)
    return entries, exits