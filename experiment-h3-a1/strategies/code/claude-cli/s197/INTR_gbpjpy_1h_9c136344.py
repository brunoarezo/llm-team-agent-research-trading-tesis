import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_fin_asia": (2, 12, "int"),
    "mult_atr": (0.2, 2.5, "float"),
    "hold_bars": (2, 20, "int"),
    "stop_atr": (0.3, 3.0, "float"),
    "hora_fin_ny": (14, 23, "int"),
}


def _atr14(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(14).mean()


def indicators(df, hora_fin_asia, mult_atr, hold_bars, stop_atr, hora_fin_ny):
    hour = df.index.hour
    last_asia_hour = int(hora_fin_asia - 1) % 24

    atr = _atr14(df)

    is_last_asia_bar = hour == last_asia_hour
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    close_pos_raw = (df["close"] - df["low"]) / rng

    # Valores solo definidos en la ultima barra asiatica de cada sesion,
    # NaN en el resto; ffill solo propaga hacia adelante (causal).
    asia_close_masked = df["close"].where(is_last_asia_bar)
    asia_atr_masked = atr.where(is_last_asia_bar)
    asia_close_pos_masked = close_pos_raw.where(is_last_asia_bar)

    asia_close_today = asia_close_masked.ffill()
    asia_atr_today = asia_atr_masked.ffill()
    asia_close_pos_today = asia_close_pos_masked.ffill()

    # Serie a frecuencia de sesion (una fila por dia con barra asiatica final):
    # shift(1) aqui es un rezago de UNA sesion completa (dato pasado), no futuro.
    asia_close_only = asia_close_masked.dropna()
    prev_asia_close_only = asia_close_only.shift(1)
    prev_asia_close_today = prev_asia_close_only.reindex(df.index).ffill()

    d_desplazamiento = (asia_close_today - prev_asia_close_today) / asia_atr_today

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr
    out["asia_close_today"] = asia_close_today
    out["prev_asia_close"] = prev_asia_close_today
    out["d_desplazamiento"] = d_desplazamiento
    out["asia_close_pos"] = asia_close_pos_today
    out["is_entry_hour"] = (hour == int(hora_fin_asia) % 24).astype(float)
    return out


def generate_signals(df, hora_fin_asia, mult_atr, hold_bars, stop_atr, hora_fin_ny):
    ind = indicators(df, hora_fin_asia, mult_atr, hold_bars, stop_atr, hora_fin_ny)

    entry_hour = int(hora_fin_asia) % 24
    fin_ny_hour = int(hora_fin_ny) % 24
    hour = df.index.hour
    day = df.index.normalize()

    raw_bearish_d = ind["d_desplazamiento"] <= -float(mult_atr)
    raw_exhaustion = ind["asia_close_pos"] > 0.5
    entry_condition = (hour == entry_hour) & raw_bearish_d.fillna(False) & raw_exhaustion.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    atr_vals = ind["atr14"].values
    low_vals = df["low"].values
    open_vals = df["open"].values
    entry_cond_vals = entry_condition.values
    hour_vals = hour.values
    day_vals = day.values

    in_position = False
    entry_i = -1
    stop_level = np.nan
    entry_day = None

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            hit_stop = (not np.isnan(stop_level)) and (low_vals[i] <= stop_level)
            hit_hold = bars_held >= int(hold_bars)
            hit_session_end = (day_vals[i] == entry_day) and (hour_vals[i] >= fin_ny_hour)
            hit_day_change = day_vals[i] != entry_day

            if hit_stop or hit_hold or hit_session_end or hit_day_change:
                exits.iloc[i] = True
                in_position = False
        else:
            if entry_cond_vals[i] and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_i = i
                stop_level = open_vals[i] - float(stop_atr) * atr_vals[i]
                entry_day = day_vals[i]

    if in_position:
        exits.iloc[n - 1] = True

    return entries, exits