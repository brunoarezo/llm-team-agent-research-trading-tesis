import numpy as np
import pandas as pd

PARAM_SPACE = {
    "drop_bars": (3, 24, "int"),
    "k": (0.5, 3.0, "float"),
    "ma_salida": (3, 20, "int"),
    "hold_max": (6, 72, "int"),
    "stop_atr": (1.0, 6.0, "float"),
}


def _atr(df, periodo=24):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, drop_bars, k, ma_salida, hold_max, stop_atr):
    close = df["close"]
    atr = _atr(df, 24)

    ret_n = (close / close.shift(drop_bars)) - 1
    umbral_caida = -k * (atr / close) * np.sqrt(drop_bars)

    sma_salida = close.rolling(ma_salida, min_periods=ma_salida).mean()

    hora = df.index.hour
    dia_semana = df.index.dayofweek  # 0=lunes ... 5=sabado, 6=domingo

    ventana_fin_semana = dia_semana.isin([5, 6])
    ventana_horaria = (hora >= 22) | (hora < 6)

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["atr"] = atr
    out["umbral_caida"] = umbral_caida
    out["sma_salida"] = sma_salida
    out["ventana_fin_semana"] = ventana_fin_semana
    out["ventana_horaria"] = ventana_horaria
    out["stop_level_ref"] = close - stop_atr * atr
    out["hold_max_param"] = hold_max
    return out


def generate_signals(df, drop_bars, k, ma_salida, hold_max, stop_atr):
    close = df["close"]
    ind = indicators(df, drop_bars, k, ma_salida, hold_max, stop_atr)

    solo_fin_semana = True
    ventana = ind["ventana_fin_semana"] if solo_fin_semana else ind["ventana_horaria"]

    caida_excesiva = ind["ret_n"] < ind["umbral_caida"]
    entries_raw = (caida_excesiva & ventana).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    atr_vals = ind["atr"].values
    close_vals = close.values
    sma_vals = ind["sma_salida"].values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
        else:
            bars_held = i - entry_idx
            stop_level = entry_price - stop_atr * atr_vals[entry_idx] if not np.isnan(atr_vals[entry_idx]) else np.nan

            hit_target = (not np.isnan(sma_vals[i])) and close_vals[i] > sma_vals[i]
            hit_hold_max = bars_held >= hold_max
            hit_stop = (not np.isnan(stop_level)) and close_vals[i] < stop_level

            if hit_target or hit_hold_max or hit_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    return entries, exits