import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_barras": (2, 6, "int"),
    "caida_atr": (1.0, 3.5, "float"),
    "act_ratio": (0.5, 1.3, "float"),
    "hold_max": (4, 30, "int"),
    "stop_atr": (1.5, 3.5, "float"),
}

# Ventana de financiación cerrada fijada por la tesis (no son grados de libertad
# de ajuste de la señal, sino la definición estructural del fenómeno: fin de
# semana completo + tramo nocturno sin bancos en días hábiles).
_HORA_INI_NOCHE = 22
_HORA_FIN_NOCHE = 7


def indicators(df, n_barras, caida_atr, act_ratio, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr48 = tr.rolling(48, min_periods=48).mean()

    ret_n = close - close.shift(n_barras)

    vol_sum_n = volume.rolling(n_barras, min_periods=n_barras).sum()
    vol_mean_base = volume.rolling(192, min_periods=192).mean()
    expected_vol_n = vol_mean_base * n_barras

    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour

    weekend_mask = pd.Series((dow == 5) | (dow == 6), index=idx)

    if _HORA_INI_NOCHE <= _HORA_FIN_NOCHE:
        night_hours = (hour >= _HORA_INI_NOCHE) & (hour < _HORA_FIN_NOCHE)
    else:
        night_hours = (hour >= _HORA_INI_NOCHE) | (hour < _HORA_FIN_NOCHE)
    night_mask = pd.Series(((dow >= 0) & (dow <= 4)) & night_hours, index=idx)

    funding_closed = weekend_mask | night_mask

    cond_drop = ret_n < (-caida_atr * atr48)
    cond_activity = vol_sum_n < (act_ratio * expected_vol_n)
    cond_bounce = close > low

    out = pd.DataFrame(index=idx)
    out["atr48"] = atr48
    out["ret_n"] = ret_n
    out["vol_sum_n"] = vol_sum_n
    out["expected_vol_n"] = expected_vol_n
    out["funding_closed"] = funding_closed.astype(float)
    out["cond_drop"] = cond_drop.astype(float)
    out["cond_activity"] = cond_activity.astype(float)
    out["cond_bounce"] = cond_bounce.astype(float)
    out["entry_raw"] = (
        cond_drop & cond_activity & funding_closed & cond_bounce
    ).astype(float)

    return out


def generate_signals(df, n_barras, caida_atr, act_ratio, hold_max, stop_atr):
    ind = indicators(df, n_barras, caida_atr, act_ratio, hold_max, stop_atr)

    close = df["close"].to_numpy()
    atr48 = ind["atr48"].to_numpy()
    entry_raw = ind["entry_raw"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    ref_close = np.nan
    stop_price = np.nan

    for i in range(n):
        if not in_position:
            if (
                entry_raw[i] == 1.0
                and not np.isnan(atr48[i])
                and i - n_barras >= 0
            ):
                entries[i] = True
                in_position = True
                entry_bar = i
                ref_close = close[i - n_barras]
                stop_price = close[i] - stop_atr * atr48[i]
        else:
            held = i - entry_bar
            hit_target = close[i] >= ref_close
            hit_stop = close[i] <= stop_price
            hit_time = held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_bar = -1
                ref_close = np.nan
                stop_price = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits