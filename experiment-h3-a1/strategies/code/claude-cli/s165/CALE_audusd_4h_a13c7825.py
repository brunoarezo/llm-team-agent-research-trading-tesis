import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "bloque_h": (0, 5, "int"),
    "dia_entrada": (0, 4, "int"),
    "lookback_d": (3, 10, "int"),
    "hold_bars": (2, 18, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _dias_completos_retorno(df, lookback_d):
    close_diario = df["close"].resample("1D").last().ffill()
    ret = (close_diario / close_diario.shift(lookback_d) - 1.0)
    ret_barras = ret.reindex(df.index, method="ffill")
    dia_actual = df.index.floor("D")
    fecha_de_referencia = ret.index.to_series().reindex(dia_actual.map(lambda d: d), method=None)
    ret_shift1 = ret.shift(1).reindex(df.index, method="ffill")
    return ret_shift1


def indicators(df, bloque_h, dia_entrada, lookback_d, hold_bars, stop_atr):
    idx = df.index

    close_diario = df["close"].resample("1D").last().ffill()
    ret_diario = close_diario / close_diario.shift(lookback_d) - 1.0
    ret_cerrado = ret_diario.shift(1)
    retorno_lookback = ret_cerrado.reindex(idx, method="ffill")

    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    horas = idx.hour
    bloque = (horas // 4).astype(float)
    dia_semana = idx.dayofweek.astype(float)

    out = pd.DataFrame(index=idx)
    out["retorno_lookback"] = retorno_lookback
    out["atr14"] = atr14
    out["bloque_horario"] = bloque
    out["dia_semana"] = dia_semana
    return out


def generate_signals(df, bloque_h, dia_entrada, lookback_d, hold_bars, stop_atr):
    ind = indicators(df, bloque_h, dia_entrada, lookback_d, hold_bars, stop_atr)

    idx = df.index
    bloque = idx.hour // 4
    dia_semana = idx.dayofweek

    condicion_bloque = (bloque == bloque_h) & (dia_semana == dia_entrada)
    condicion_retorno = ind["retorno_lookback"] < 0.0
    datos_validos = ind["retorno_lookback"].notna() & ind["atr14"].notna()

    entries = condicion_bloque & condicion_retorno & datos_validos
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=idx)
    close = df["close"].values
    atr_vals = ind["atr14"].values
    entry_idx_list = np.where(entries.values)[0]

    en_posicion = False
    salida_objetivo = -1
    precio_entrada = np.nan
    stop_nivel = np.nan

    entradas_arr = entries.values
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            if not np.isnan(stop_nivel) and close[i] < stop_nivel:
                exits_arr[i] = True
                en_posicion = False
            elif i >= salida_objetivo:
                exits_arr[i] = True
                en_posicion = False
            continue

        if entradas_arr[i]:
            en_posicion = True
            precio_entrada = close[i]
            atr_actual = atr_vals[i]
            stop_nivel = precio_entrada - stop_atr * atr_actual if not np.isnan(atr_actual) else np.nan
            salida_objetivo = min(i + hold_bars, n - 1)

    exits = pd.Series(exits_arr, index=idx)

    return entries, exits