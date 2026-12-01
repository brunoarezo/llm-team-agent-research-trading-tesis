import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_horas": (2.0, 12.0, "float"),
    "gap_min": (0.001, 0.01, "float"),
    "rango_max": (1.0, 5.0, "float"),
    "hold_bars": (1, 10, "int"),
}


def indicators(df, gap_horas, gap_min, rango_max, hold_bars):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    close_prev = close.shift(1)

    # Hueco de apertura vs cierre anterior (usa solo datos ya cerrados)
    gap = open_ / close_prev - 1.0

    # True range y ATR de 20 barras, sin lookahead
    tr1 = high - low
    tr2 = (high - close_prev).abs()
    tr3 = (low - close_prev).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr20 = tr.rolling(window=20, min_periods=20).mean()

    # Detección de la barra de reapertura tras la pausa diaria
    time_diff_hours = df.index.to_series().diff().dt.total_seconds() / 3600.0
    es_reapertura = (time_diff_hours > gap_horas).astype(float)

    rango_barra = high - low
    rango_sobre_atr = rango_barra / atr20

    out = pd.DataFrame(index=df.index)
    out["gap"] = gap
    out["atr20"] = atr20
    out["rango_barra"] = rango_barra
    out["rango_sobre_atr"] = rango_sobre_atr
    out["es_reapertura"] = es_reapertura
    out["close_prev_hueco"] = close_prev
    return out


def generate_signals(df, gap_horas, gap_min, rango_max, hold_bars):
    ind = indicators(df, gap_horas, gap_min, rango_max, hold_bars)

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    close = df["close"].to_numpy(copy=True)
    gap = ind["gap"].to_numpy(copy=True)
    atr = ind["atr20"].to_numpy(copy=True)
    rango_barra = ind["rango_barra"].to_numpy(copy=True)
    es_reap = ind["es_reapertura"].to_numpy(copy=True)
    close_prev_hueco_arr = ind["close_prev_hueco"].to_numpy(copy=True)

    in_position = False
    bars_in_pos = 0
    nivel_relleno = np.nan

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            relleno_completo = (not np.isnan(nivel_relleno)) and (close[i] >= nivel_relleno)
            if bars_in_pos >= hold_bars or relleno_completo:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
                nivel_relleno = np.nan
            continue

        if i == 0:
            continue
        if np.isnan(atr[i]) or np.isnan(gap[i]) or atr[i] <= 0:
            continue

        condicion_reapertura = es_reap[i] > 0.5
        condicion_hueco_bajista = gap[i] < -gap_min
        condicion_rango_normal = rango_barra[i] <= rango_max * atr[i]

        if condicion_reapertura and condicion_hueco_bajista and condicion_rango_normal:
            entries_arr[i] = True
            in_position = True
            bars_in_pos = 0
            nivel_relleno = close_prev_hueco_arr[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits