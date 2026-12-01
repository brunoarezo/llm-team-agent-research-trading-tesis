import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dias_entrada": (1, 3, "int"),
    "n_lookback": (3, 12, "int"),
    "umbral_debilidad": (0.2, 2.5, "float"),
    "n_vol": (10, 60, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, dias_entrada, n_lookback, umbral_debilidad, n_vol, hold_bars):
    close = df["close"]
    log_close = np.log(close)

    ret_acum = log_close - log_close.shift(n_lookback)

    log_ret = log_close.diff()
    sigma = log_ret.rolling(window=n_vol, min_periods=n_vol).std()

    umbral_negativo = -umbral_debilidad * sigma

    dow = df.index.dayofweek
    dow_series = pd.Series(dow, index=df.index)

    if dias_entrada == 1:
        dias_validos = {0}
    elif dias_entrada == 2:
        dias_validos = {1}
    else:
        dias_validos = {0, 1}

    dia_valido = dow_series.isin(dias_validos)

    out = pd.DataFrame(index=df.index)
    out["ret_acum"] = ret_acum
    out["sigma"] = sigma
    out["umbral_negativo"] = umbral_negativo
    out["dia_valido"] = dia_valido.astype(float)
    return out


def generate_signals(df, dias_entrada, n_lookback, umbral_debilidad, n_vol, hold_bars):
    ind = indicators(df, dias_entrada, n_lookback, umbral_debilidad, n_vol, hold_bars)

    ret_acum = ind["ret_acum"]
    umbral_negativo = ind["umbral_negativo"]
    dia_valido = ind["dia_valido"] > 0.5

    condicion_debilidad = ret_acum < umbral_negativo

    entries_raw = dia_valido & condicion_debilidad
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    log_close = np.log(close)
    sigma_vals = ind["sigma"].values

    in_position = False
    entry_idx = -1
    tp_sigma = 1.5

    entries_arr = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                entries.iloc[i] = True
        else:
            bars_held = i - entry_idx
            sigma_at_entry = sigma_vals[entry_idx]
            ret_since_entry = log_close[i] - log_close[entry_idx]

            hit_tp = False
            if not math.isnan(sigma_at_entry) and sigma_at_entry > 0:
                hit_tp = ret_since_entry > tp_sigma * sigma_at_entry

            if bars_held >= hold_bars or hit_tp:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits