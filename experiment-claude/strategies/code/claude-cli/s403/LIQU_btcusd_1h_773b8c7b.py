import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (8, 80, "int"),
    "rechazo_frac": (0.35, 0.9, "float"),
    "tics_ratio": (0.4, 1.3, "float"),
    "hold_bars": (2, 16, "int"),
}


def indicators(df, lookback, rechazo_frac, tics_ratio, hold_bars):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    volume = df["volume"]

    rng = (high - low).replace(0, np.nan)

    # mínimo más bajo de las lookback barras previas (sin incluir la actual)
    min_prev = low.shift(1).rolling(lookback, min_periods=lookback).min()
    # máximo de esas mismas barras previas, usado para la salida anticipada
    max_prev = high.shift(1).rolling(lookback, min_periods=lookback).max()

    es_minimo_barrido = low <= min_prev

    recuperacion = (close - low) / rng
    rechazo_ok = recuperacion > rechazo_frac

    tics_ma = volume.rolling(50, min_periods=50).mean()
    tics_ratio_actual = volume / tics_ma
    liquidacion_sin_info = tics_ratio_actual < tics_ratio

    out = pd.DataFrame(index=df.index)
    out["min_prev"] = min_prev
    out["max_prev"] = max_prev
    out["recuperacion"] = recuperacion
    out["tics_ratio_actual"] = tics_ratio_actual
    out["es_minimo_barrido"] = es_minimo_barrido.astype(float)
    out["rechazo_ok"] = rechazo_ok.astype(float)
    out["liquidacion_sin_info"] = liquidacion_sin_info.astype(float)
    return out


def generate_signals(df, lookback, rechazo_frac, tics_ratio, hold_bars):
    ind = indicators(df, lookback, rechazo_frac, tics_ratio, hold_bars)

    señal = (
        (ind["es_minimo_barrido"] > 0)
        & (ind["rechazo_ok"] > 0)
        & (ind["liquidacion_sin_info"] > 0)
    ).fillna(False)

    entries = señal.copy()
    exits = pd.Series(False, index=df.index)

    close = df["close"]
    max_prev = ind["max_prev"]

    n = len(df)
    idx_arr = np.arange(n)
    entry_positions = idx_arr[entries.values]

    for pos in entry_positions:
        limite_tiempo = min(pos + hold_bars, n - 1)
        max_ref = max_prev.iloc[pos]

        salida_pos = limite_tiempo
        if not pd.isna(max_ref):
            rango_fin = min(pos + hold_bars, n - 1)
            for j in range(pos + 1, rango_fin + 1):
                if close.iloc[j] > max_ref:
                    salida_pos = j
                    break

        exits.iloc[salida_pos] = True

    return entries, exits