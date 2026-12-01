import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_ctx": (200, 800, "int"),
    "p_mecha": (80.0, 97.0, "float"),
    "k_rango": (1.0, 2.5, "float"),
    "n_tend": (150, 600, "int"),
    "hold_max": (6, 32, "int"),
}


def _mecha_inferior(df):
    open_ = df["open"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)

    rango = high - low
    cuerpo_inf = np.minimum(open_, close)
    mecha_inf = np.where(rango > 0, (cuerpo_inf - low) / rango, 0.0)

    return (
        pd.Series(rango, index=df.index, dtype=float),
        pd.Series(mecha_inf, index=df.index, dtype=float),
    )


def indicators(df, n_ctx, p_mecha, k_rango, n_tend, hold_max):
    rango, mecha_inf = _mecha_inferior(df)

    rango_prev = rango.shift(1)
    mecha_prev = mecha_inf.shift(1)

    umbral_mecha = mecha_prev.rolling(n_ctx, min_periods=n_ctx).quantile(p_mecha / 100.0)
    mediana_rango = rango_prev.rolling(n_ctx, min_periods=n_ctx).median()
    media_tend = df["close"].shift(1).rolling(n_tend, min_periods=n_tend).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["mecha_inf"] = mecha_inf
    out["umbral_mecha"] = umbral_mecha
    out["mediana_rango"] = mediana_rango
    out["media_tend"] = media_tend
    return out


def generate_signals(df, n_ctx, p_mecha, k_rango, n_tend, hold_max):
    ind = indicators(df, n_ctx, p_mecha, k_rango, n_tend, hold_max)

    close = df["close"]
    high = df["high"]
    low = df["low"]

    cond_mecha = ind["mecha_inf"] > ind["umbral_mecha"]
    cond_rango = ind["rango"] > (k_rango * ind["mediana_rango"])
    cond_tend = close > ind["media_tend"]

    entry_cond = (cond_mecha & cond_rango & cond_tend).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    high_arr = high.to_numpy(dtype=float)
    low_arr = low.to_numpy(dtype=float)
    close_arr = close.to_numpy(dtype=float)

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    entry_low = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if close_arr[i] > entry_high:
                exits[i] = True
                in_position = False
            elif close_arr[i] < entry_low:
                exits[i] = True
                in_position = False
            elif bars_held >= hold_max:
                exits[i] = True
                in_position = False

        if (not in_position) and entry_cond[i]:
            entries[i] = True
            in_position = True
            entry_idx = i
            entry_high = high_arr[i]
            entry_low = low_arr[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s