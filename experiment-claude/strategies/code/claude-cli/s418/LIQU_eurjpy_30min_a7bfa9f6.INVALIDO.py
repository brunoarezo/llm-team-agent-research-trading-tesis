import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (0, 10, "int"),
    "umbral_sigma": (1.0, 3.5, "float"),
    "vent_vol": (20, 150, "int"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, hora_inicio, umbral_sigma, vent_vol, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()

    # Estadísticos calculados solo con información hasta la barra anterior
    # (rolling sobre la serie y luego shift(1) para excluir la barra actual).
    roll_std = ret.rolling(vent_vol, min_periods=vent_vol).std().shift(1)

    rng = high - low
    roll_range_mean = rng.rolling(vent_vol, min_periods=vent_vol).mean().shift(1)

    roll_vol_median = volume.rolling(vent_vol, min_periods=vent_vol).median().shift(1)

    rng_safe = rng.replace(0, np.nan)
    quartile_pos = (close - low) / rng_safe

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["roll_std"] = roll_std
    out["rng"] = rng
    out["roll_range_mean"] = roll_range_mean
    out["roll_vol_median"] = roll_vol_median
    out["quartile_pos"] = quartile_pos
    out["hour"] = hour
    return out


def generate_signals(df, hora_inicio, umbral_sigma, vent_vol, hold_bars):
    ind = indicators(df, hora_inicio, umbral_sigma, vent_vol, hold_bars)

    hora_fin = hora_inicio + 3
    mask_hour = (ind["hour"] >= hora_inicio) & (ind["hour"] < hora_fin)

    cond_magnitude = (ind["ret"] < 0) & (ind["ret"].abs() > umbral_sigma * ind["roll_std"])
    cond_nonconfirm = (ind["quartile_pos"] < 0.35) & (ind["rng"] <= 2.5 * ind["roll_range_mean"])
    cond_activity = df["volume"] < ind["roll_vol_median"]

    raw_entry = (mask_hour & cond_magnitude & cond_nonconfirm & cond_activity).fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    raw = raw_entry.to_numpy()
    range_mean = ind["roll_range_mean"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    prev_close_ref = np.nan
    entry_low_ref = np.nan
    range_mean_ref = np.nan
    bars_held = 0

    for i in range(n):
        if not in_pos:
            if i >= 1 and raw[i] and not np.isnan(range_mean[i]):
                entries[i] = True
                in_pos = True
                prev_close_ref = close[i - 1]
                entry_low_ref = low[i]
                range_mean_ref = range_mean[i]
                bars_held = 0
        else:
            bars_held += 1
            cond_a = close[i] > prev_close_ref  # reversión completada
            cond_b = bars_held >= hold_bars  # tiempo máximo
            cond_c = (not np.isnan(range_mean_ref)) and (
                close[i] < (entry_low_ref - 0.5 * range_mean_ref)
            )  # el desplazamiento era información, se corta
            if cond_a or cond_b or cond_c:
                exits[i] = True
                in_pos = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits