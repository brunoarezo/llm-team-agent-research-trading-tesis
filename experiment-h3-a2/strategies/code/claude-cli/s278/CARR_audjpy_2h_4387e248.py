import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ancla": (10, 60, "int"),
    "pct_actividad": (10.0, 40.0, "float"),
    "pct_rango": (10.0, 60.0, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_ancla, pct_actividad, pct_rango, hold_max):
    close = df["close"]
    volume = df["volume"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ancla = close.rolling(n_ancla, min_periods=n_ancla).mean()

    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    rango_medio = true_range.rolling(n_ancla, min_periods=n_ancla).mean()

    def _pct_rank(window):
        arr = window.values
        last = arr[-1]
        return (arr <= last).sum() / len(arr) * 100.0

    vol_pct_rank = volume.rolling(n_ancla, min_periods=n_ancla).apply(
        _pct_rank, raw=False
    )
    rango_pct_rank = true_range.rolling(n_ancla, min_periods=n_ancla).apply(
        _pct_rank, raw=False
    )

    out = pd.DataFrame(index=df.index)
    out["ancla"] = ancla
    out["true_range"] = true_range
    out["rango_medio"] = rango_medio
    out["vol_pct_rank"] = vol_pct_rank
    out["rango_pct_rank"] = rango_pct_rank
    out["sobre_ancla"] = close > ancla
    return out


def generate_signals(df, n_ancla, pct_actividad, pct_rango, hold_max):
    ind = indicators(df, n_ancla, pct_actividad, pct_rango, hold_max)
    close = df["close"]

    contraccion_volumen = ind["vol_pct_rank"] < pct_actividad
    contraccion_rango = ind["true_range"] < (ind["rango_medio"] * (pct_rango / 100.0))
    sobre_ancla = ind["sobre_ancla"]

    entries = (sobre_ancla & contraccion_volumen & contraccion_rango).fillna(False)

    expansion_volumen = ind["vol_pct_rank"] > (100.0 - pct_actividad)
    bajo_ancla = ~sobre_ancla

    exits_condicion = (expansion_volumen.fillna(False)) | (bajo_ancla.fillna(False))

    n = len(df)
    entries_arr = entries.to_numpy()
    exits_cond_arr = exits_condicion.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if exits_cond_arr[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits