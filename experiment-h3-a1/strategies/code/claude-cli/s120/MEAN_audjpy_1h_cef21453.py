import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "range_n": (10, 48, "int"),
    "entry_pct": (0.05, 0.35, "float"),
    "k_atr": (0.5, 3.0, "float"),
    "exit_pct": (0.3, 0.7, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, range_n, entry_pct, k_atr, exit_pct, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango de las ultimas range_n barras (incluye la barra actual, sin datos futuros)
    roll_max = high.rolling(range_n, min_periods=range_n).max()
    roll_min = low.rolling(range_n, min_periods=range_n).min()
    denom = (roll_max - roll_min).replace(0, np.nan)

    # Posicion del cierre dentro de ese rango: 0 = extremo bajo, 1 = extremo alto
    range_pct = (close - roll_min) / denom

    # Cambio de precio en las ultimas 3 barras, en unidades de precio (causal)
    chg_3 = close.diff(3)

    # ATR clasico sobre range_n barras (usa el cierre previo, no futuro)
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(range_n, min_periods=range_n).mean()

    # Flag de sesion de Tokio (00:00-06:00 UTC), asumiendo indice en UTC
    hour = df.index.hour
    in_tokyo = pd.Series(
        ((hour >= 0) & (hour < 6)).astype(int), index=df.index
    )

    out = pd.DataFrame(
        {
            "range_pct": range_pct,
            "chg_3": chg_3,
            "atr": atr,
            "in_tokyo": in_tokyo,
        },
        index=df.index,
    )
    return out


def generate_signals(df, range_n, entry_pct, k_atr, exit_pct, hold_bars):
    ind = indicators(df, range_n, entry_pct, k_atr, exit_pct, hold_bars)

    range_pct = ind["range_pct"]
    chg_3 = ind["chg_3"]
    atr = ind["atr"]
    in_tokyo = ind["in_tokyo"].astype(bool)

    # Condiciones evaluadas con la informacion disponible al cierre de cada barra
    cond_low_range = range_pct < entry_pct
    cond_session = in_tokyo
    cond_flow_not_risk = (chg_3 < 0) & (chg_3.abs() < (k_atr * atr))

    raw_entry_cond = cond_low_range & cond_session & cond_flow_not_risk
    raw_exit_recovery = range_pct > exit_pct

    # Se opera con la barra previa ya cerrada: la senal se traslada una barra
    # para ejecutarse en la apertura de la barra siguiente (sin lookahead).
    entry_signal = raw_entry_cond.shift(1).fillna(False).astype(bool)
    exit_recovery_signal = raw_exit_recovery.shift(1).fillna(False).astype(bool)

    n = len(df)
    entry_arr = entry_signal.to_numpy()
    exit_arr = exit_recovery_signal.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for t in range(n):
        if in_position:
            bars_held += 1
            if exit_arr[t] or bars_held >= hold_bars:
                exits_arr[t] = True
                in_position = False
                bars_held = 0
                continue
        if not in_position:
            if entry_arr[t]:
                entries_arr[t] = True
                in_position = True
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits