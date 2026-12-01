import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_inicio": (6, 11, "int"),
    "ventana_horas": (2, 5, "int"),
    "lookback": (3, 12, "int"),
    "hold_bars": (2, 8, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _atr(df, periodo=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=periodo, min_periods=periodo).mean()
    return atr


def indicators(df, hora_inicio, ventana_horas, lookback, hold_bars, stop_atr):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    dias_reequilibrio = [2, 3]  # miercoles, jueves

    en_dia = dow.isin(dias_reequilibrio)
    hora_fin = hora_inicio + ventana_horas
    en_ventana = (hour >= hora_inicio) & (hour < hora_fin)

    ret_lookback = df["close"] - df["close"].shift(lookback)
    debilidad_previa = ret_lookback < 0

    atr14 = _atr(df, 14)

    out = pd.DataFrame(index=idx)
    out["dia_semana"] = dow
    out["hora"] = hour
    out["en_dia_reequilibrio"] = en_dia.astype(float)
    out["en_ventana_fijacion"] = en_ventana.astype(float)
    out["retorno_lookback"] = ret_lookback
    out["debilidad_previa"] = debilidad_previa.astype(float)
    out["atr14"] = atr14

    return out


def generate_signals(df, hora_inicio, ventana_horas, lookback, hold_bars, stop_atr):
    ind = indicators(df, hora_inicio, ventana_horas, lookback, hold_bars, stop_atr)

    condicion_entrada = (
        (ind["en_dia_reequilibrio"] > 0)
        & (ind["en_ventana_fijacion"] > 0)
        & (ind["debilidad_previa"] > 0)
        & ind["retorno_lookback"].notna()
        & ind["atr14"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    atr_vals = ind["atr14"].values
    cond_vals = condicion_entrada.values

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_stop = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_stop = close[i] < entry_stop
            hit_horizon = bars_held >= hold_bars
            if hit_stop or hit_horizon:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_stop = np.nan
            continue

        if cond_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_price = close[i]
            entry_stop = entry_price - stop_atr * atr_vals[i]

    return entries, exits