import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_larga": (40, 120, "int"),   # SMA de tendencia (largo plazo)
    "n_corta": (5, 25, "int"),     # SMA de pullback (corto plazo) y ventana de profundidad
    "d": (0.3, 2.5, "float"),      # profundidad mínima del retroceso, en múltiplos de ATR(14)
    "hold_max": (5, 60, "int"),    # barras máximas en posición
}


def indicators(df, n_larga, n_corta, d, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # --- Tendencia de fondo ---
    sma_larga = close.rolling(n_larga).mean()
    slope_len = max(2, n_larga // 4)
    slope_larga = sma_larga.diff(slope_len)

    # --- Pullback de corto plazo ---
    sma_corta = close.rolling(n_corta).mean()

    # --- ATR(14) clásico, solo con datos pasados ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    # --- Profundidad del retroceso: rango reciente sobre la misma ventana n_corta ---
    recent_high = high.rolling(n_corta).max()
    recent_low = low.rolling(n_corta).min()
    depth = recent_high - recent_low

    # --- Condiciones intermedias (booleanas, derivadas de lo anterior) ---
    trend_up = (close > sma_larga) & (slope_larga > 0)
    was_below = close.shift(1) < sma_corta.shift(1)
    back_above = close > sma_corta
    cross_up = was_below & back_above
    depth_ok = depth >= (d * atr14)
    exit_trend = close < sma_larga

    out = pd.DataFrame(
        {
            "sma_larga": sma_larga,
            "slope_larga": slope_larga,
            "sma_corta": sma_corta,
            "atr14": atr14,
            "recent_high": recent_high,
            "recent_low": recent_low,
            "depth": depth,
            "trend_up": trend_up,
            "cross_up": cross_up,
            "depth_ok": depth_ok,
            "exit_trend": exit_trend,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_larga, n_corta, d, hold_max):
    ind = indicators(df, n_larga, n_corta, d, hold_max)
    close = df["close"]
    sma_larga = ind["sma_larga"]

    raw_entry = (ind["trend_up"] & ind["cross_up"] & ind["depth_ok"]).fillna(False)
    exit_trend = ind["exit_trend"].fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    raw_entry_vals = raw_entry.values
    exit_trend_vals = exit_trend.values
    close_vals = close.values
    sma_larga_vals = sma_larga.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            trend_break = bool(exit_trend_vals[i]) if not np.isnan(sma_larga_vals[i]) else False
            if trend_break or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False

    return entries, exits