import pandas as pd
import numpy as np

PARAM_SPACE = {
    "act_len": (2, 10, "int"),
    "act_pct": (10.0, 50.0, "float"),
    "drop_len": (3, 15, "int"),
    "drop_mult": (0.5, 2.5, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, act_len, act_pct, drop_len, drop_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # --- actividad de tics (proxy: volumen) sobre las últimas act_len barras ---
    vol_sum = volume.rolling(act_len, min_periods=act_len).sum()

    # percentil móvil (act_pct) de la distribución de vol_sum en las últimas 400 barras
    vol_threshold = vol_sum.rolling(400, min_periods=max(act_len * 5, 50)).quantile(
        act_pct / 100.0
    )

    # --- concesión: retorno acumulado de las últimas drop_len barras ---
    drop_ret = close.pct_change(drop_len)

    # desviación típica de esos retornos de drop_len barras, medida en 300 barras
    drop_std = drop_ret.rolling(300, min_periods=max(drop_len * 5, 30)).std()

    # calidad de la barra de entrada: cierre por encima de la mitad de su rango
    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    out = pd.DataFrame(
        {
            "vol_sum": vol_sum,
            "vol_threshold": vol_threshold,
            "drop_ret": drop_ret,
            "drop_std": drop_std,
            "close_position": close_position,
        },
        index=df.index,
    )
    return out


def generate_signals(df, act_len, act_pct, drop_len, drop_mult, hold_max):
    ind = indicators(df, act_len, act_pct, drop_len, drop_mult, hold_max)

    close = df["close"]
    n = len(df)

    dow = df.index.dayofweek
    is_weekend = (dow == 5) | (dow == 6)
    is_monday = dow == 0

    low_activity = ind["vol_sum"] < ind["vol_threshold"]
    drop_cond = ind["drop_ret"] < (-drop_mult * ind["drop_std"])
    bar_quality = ind["close_position"] > 0.5

    raw_entry = (
        is_weekend.to_numpy()
        & low_activity.fillna(False).to_numpy()
        & drop_cond.fillna(False).to_numpy()
        & bar_quality.fillna(False).to_numpy()
    )

    drop_ret_vals = ind["drop_ret"].to_numpy()
    close_vals = close.to_numpy()
    is_monday_vals = is_monday.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = None
    entry_idx = None
    target_recovery = None

    for i in range(n):
        if not in_position:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_idx = i
                drop_magnitude = abs(drop_ret_vals[i])
                if not np.isfinite(drop_magnitude):
                    drop_magnitude = 0.0
                target_recovery = 0.6 * drop_magnitude
        else:
            bars_held = i - entry_idx
            cum_ret = close_vals[i] / entry_price - 1.0
            recovered = cum_ret >= target_recovery
            monday_close = bool(is_monday_vals[i])
            timed_out = bars_held >= hold_max

            if recovered or monday_close or timed_out:
                exits[i] = True
                in_position = False
                entry_price = None
                entry_idx = None
                target_recovery = None

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits