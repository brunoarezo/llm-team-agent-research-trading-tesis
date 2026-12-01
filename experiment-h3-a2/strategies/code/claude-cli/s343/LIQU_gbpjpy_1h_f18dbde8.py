import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "atr_len": (5, 30, "int"),
    "mult_rango": (1.2, 4.0, "float"),
    "frac_recup": (0.3, 0.8, "float"),
    "stop_atr": (0.5, 3.0, "float"),
}

HORA_INI = 21
HORA_FIN = 7
HOLD_MAX = 24


def _en_ventana(hora, hora_ini, hora_fin):
    if hora_ini <= hora_fin:
        return (hora >= hora_ini) & (hora < hora_fin)
    else:
        return (hora >= hora_ini) | (hora < hora_fin)


def indicators(df, lookback, atr_len, mult_rango, frac_recup, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    min_prev = low.shift(1).rolling(lookback, min_periods=lookback).min()
    max_prev = high.shift(1).rolling(lookback, min_periods=lookback).max()

    rango_barra = (high - low)
    recup_level = low + frac_recup * (high - low)

    barrido = low < min_prev
    caida_mecanica = rango_barra >= (mult_rango * atr)
    absorcion = close > recup_level

    hora = pd.Series(df.index.hour, index=df.index)
    ventana = _en_ventana(hora, HORA_INI, HORA_FIN)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["min_prev"] = min_prev
    out["max_prev"] = max_prev
    out["rango_barra"] = rango_barra
    out["recup_level"] = recup_level
    out["barrido"] = barrido
    out["caida_mecanica"] = caida_mecanica
    out["absorcion"] = absorcion
    out["ventana"] = ventana
    out["stop_atr_val"] = stop_atr
    return out


def generate_signals(df, lookback, atr_len, mult_rango, frac_recup, stop_atr):
    ind = indicators(df, lookback, atr_len, mult_rango, frac_recup, stop_atr)

    entradas = (
        ind["barrido"]
        & ind["caida_mecanica"]
        & ind["absorcion"]
        & ind["ventana"]
    ).fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    max_prev_arr = ind["max_prev"].values
    atr_arr = ind["atr"].values

    in_pos = False
    entry_idx = -1
    entry_low = np.nan
    target_max = np.nan
    stop_level = np.nan
    bars_held = 0

    entradas_vals = entradas.values

    for i in range(n):
        if in_pos:
            bars_held += 1
            hit_target = close[i] > target_max if not np.isnan(target_max) else False
            hit_stop = close[i] < stop_level if not np.isnan(stop_level) else False
            hit_hold = bars_held >= HOLD_MAX
            if hit_target or hit_stop or hit_hold:
                salidas.iloc[i] = True
                in_pos = False
                entry_idx = -1
                bars_held = 0
            continue

        if entradas_vals[i]:
            in_pos = True
            entry_idx = i
            entry_low = low[i]
            target_max = max_prev_arr[i]
            atr_val = atr_arr[i]
            stop_level = entry_low - stop_atr * atr_val if not np.isnan(atr_val) else -np.inf
            bars_held = 0

    return entradas, salidas