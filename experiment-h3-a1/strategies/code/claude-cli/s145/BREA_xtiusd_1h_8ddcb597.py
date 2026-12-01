import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (15, 60, "int"),
    "comp_pct": (10.0, 40.0, "float"),
    "vol_min": (30.0, 70.0, "float"),
    "trail_n": (5, 30, "int"),
    "max_hold": (10, 80, "int"),
}


def indicators(df, n_canal, comp_pct, vol_min, trail_n, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    canal_alto = high.shift(1).rolling(n_canal).max()
    canal_bajo = low.shift(1).rolling(n_canal).min()
    ancho = (canal_alto - canal_bajo) / close

    ancho_prev = ancho.shift(1)
    ancho_pct_rank = ancho_prev.rolling(500, min_periods=50).apply(
        lambda x: (x < x[-1]).sum() / (len(x) - 1) * 100.0 if len(x) > 1 else np.nan,
        raw=True,
    )

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_canal).mean()
    atr_norm = atr / close

    atr_pct_rank = atr_norm.rolling(500, min_periods=50).apply(
        lambda x: (x < x[-1]).sum() / (len(x) - 1) * 100.0 if len(x) > 1 else np.nan,
        raw=True,
    )

    trail_bajo = low.shift(1).rolling(trail_n).min()

    out = pd.DataFrame(index=df.index)
    out["canal_alto"] = canal_alto
    out["canal_bajo"] = canal_bajo
    out["ancho"] = ancho
    out["ancho_pct_rank"] = ancho_pct_rank
    out["atr_norm"] = atr_norm
    out["atr_pct_rank"] = atr_pct_rank
    out["trail_bajo"] = trail_bajo
    return out


def generate_signals(df, n_canal, comp_pct, vol_min, trail_n, max_hold):
    ind = indicators(df, n_canal, comp_pct, vol_min, trail_n, max_hold)
    close = df["close"]

    ruptura = close > ind["canal_alto"]
    compresion_previa = ind["ancho_pct_rank"] < comp_pct
    volatilidad_suficiente = ind["atr_pct_rank"] > vol_min

    entries = (ruptura & compresion_previa & volatilidad_suficiente).fillna(False)

    trail_exit = (close < ind["trail_bajo"]).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    trail_exit_arr = trail_exit.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if trail_exit_arr[i] or bars_since_entry >= max_hold:
                exits_arr[i] = True
                in_position = False
                bars_since_entry = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_since_entry = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits