import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent": (20, 500, "int"),
    "k_rango": (1.5, 8.0, "float"),
    "k_vol": (1.2, 5.0, "float"),
    "hold_bars": (1, 20, "int"),
}


def indicators(df, vent, k_rango, k_vol, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    rango_rel = (high - low) / close

    # Baseline rodante de rango_rel y volumen, calculada con la barra actual
    # incluida y luego desplazada una barra: así la propia barra extrema
    # nunca infla su propia referencia y nunca se usa información futura.
    rango_med_incl = rango_rel.rolling(window=vent, min_periods=vent).median()
    vol_mean_incl = volume.rolling(window=vent, min_periods=vent).mean()

    rango_med_base = rango_med_incl.shift(1)
    vol_mean_base = vol_mean_incl.shift(1)

    rango_ratio = rango_rel / rango_med_base
    vol_ratio = volume / vol_mean_base

    mid_range = (high + low) / 2.0
    recovery_level = low + 0.33 * (high - low)

    bajista = (close < open_).astype(float)
    recupera = (close > recovery_level).astype(float)

    raw_signal = (
        (rango_ratio > k_rango)
        & (vol_ratio > k_vol)
        & (close < open_)
        & (close > recovery_level)
    ).astype(float)

    out = pd.DataFrame(
        {
            "rango_rel": rango_rel,
            "rango_ratio": rango_ratio,
            "vol_ratio": vol_ratio,
            "mid_range": mid_range,
            "recovery_level": recovery_level,
            "bajista": bajista,
            "recupera": recupera,
            "raw_signal": raw_signal,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vent, k_rango, k_vol, hold_bars):
    ind = indicators(df, vent, k_rango, k_vol, hold_bars)

    raw_signal = ind["raw_signal"].fillna(0).astype(bool)

    # La señal se detecta sobre la barra de cierre i (ya cerrada); la
    # operación se abre en la barra siguiente i+1.
    entries_raw = raw_signal.shift(1).fillna(False).astype(bool)
    target_raw = ind["mid_range"].shift(1)

    n = len(df)
    close_vals = df["close"].values
    entries_vals = entries_raw.values
    target_vals = target_raw.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    bars_held = 0
    cur_target = np.nan

    for i in range(n):
        if in_pos:
            bars_held += 1
            reached_target = (not np.isnan(cur_target)) and (close_vals[i] >= cur_target)
            if reached_target or bars_held >= hold_bars:
                exits[i] = True
                in_pos = False

        if (not in_pos) and entries_vals[i]:
            entries[i] = True
            in_pos = True
            bars_held = 0
            cur_target = target_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits