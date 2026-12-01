import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 22, "int"),
    "n_back": (2, 10, "int"),
    "hold_bars": (2, 20, "int"),
    "tp_mult": (0.5, 4.0, "float"),
    "sl_mult": (0.5, 4.0, "float"),
}


def indicators(df, hora_entrada, n_back, hold_bars, tp_mult, sl_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # retorno acumulado de las ultimas n_back barras ya cerradas (sin mirar la barra actual)
    ret_back = close.shift(1) / close.shift(1 + n_back) - 1.0

    # rango verdadero medio de las ultimas n_back barras cerradas
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_back = tr.shift(1).rolling(n_back).mean()

    dow = df.index.dayofweek
    hour = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["ret_back"] = ret_back
    out["atr_back"] = atr_back
    out["dow"] = dow
    out["hour"] = hour
    return out


def generate_signals(df, hora_entrada, n_back, hold_bars, tp_mult, sl_mult):
    ind = indicators(df, hora_entrada, n_back, hold_bars, tp_mult, sl_mult)

    dia_entrada = {0, 1}  # lunes y martes

    es_dia = ind["dow"].isin(dia_entrada)
    es_hora = ind["hour"] == hora_entrada
    debilidad = ind["ret_back"] < 0

    cond_entrada = es_dia & es_hora & debilidad & ind["ret_back"].notna() & ind["atr_back"].notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    atr_back = ind["atr_back"].values

    in_pos = False
    entry_idx = -1
    entry_price = np.nan
    atr_at_entry = np.nan

    cond_arr = cond_entrada.values

    for i in range(n):
        if not in_pos:
            if cond_arr[i] and i + 1 < n:
                # entra en la apertura de la barra siguiente
                entries.iloc[i + 1] = True
                in_pos = True
                entry_idx = i + 1
                entry_price = df["open"].iloc[i + 1]
                atr_at_entry = atr_back[i]
        else:
            bars_held = i - entry_idx
            price = close[i]
            atr_ref = atr_at_entry if not np.isnan(atr_at_entry) else 0.0

            hit_time = bars_held >= hold_bars
            hit_tp = (not np.isnan(atr_ref)) and atr_ref > 0 and (price - entry_price) >= tp_mult * atr_ref
            hit_sl = (not np.isnan(atr_ref)) and atr_ref > 0 and (price - entry_price) <= -sl_mult * atr_ref

            if hit_time or hit_tp or hit_sl:
                exits.iloc[i] = True
                in_pos = False
                entry_idx = -1
                entry_price = np.nan
                atr_at_entry = np.nan

    return entries, exits