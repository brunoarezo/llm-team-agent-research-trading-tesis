import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_semana": (0, 4, "int"),
    "ma_periodo": (5, 30, "int"),
    "hold_bars": (2, 12, "int"),
    "atr_periodo": (5, 30, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, dia_semana, ma_periodo, hold_bars, atr_periodo, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_periodo, min_periods=ma_periodo).mean()

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()

    weekday = df.index.dayofweek
    es_dia_objetivo = pd.Series(weekday == dia_semana, index=df.index)

    close_bajo_ma = close < ma

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["atr"] = atr
    out["close_bajo_ma"] = close_bajo_ma.astype(float)
    out["es_dia_objetivo"] = es_dia_objetivo.astype(float)

    return out


def generate_signals(df, dia_semana, ma_periodo, hold_bars, atr_periodo, stop_atr):
    ind = indicators(df, dia_semana, ma_periodo, hold_bars, atr_periodo, stop_atr)
    close = df["close"]

    weekday = df.index.dayofweek
    fecha = pd.Series(df.index.date, index=df.index)

    es_primera_barra_dia = fecha != fecha.shift(1)
    es_dia_objetivo = pd.Series(weekday == dia_semana, index=df.index)

    condicion_recomposicion = ind["close_bajo_ma"].astype(bool)

    entries = (es_dia_objetivo & es_primera_barra_dia & condicion_recomposicion).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    atr = ind["atr"]

    entry_idx = np.flatnonzero(entries.values)

    for idx in entry_idx:
        precio_entrada = close.iloc[idx]
        atr_entrada = atr.iloc[idx]

        idx_salida_programada = min(idx + hold_bars, n - 1)

        idx_salida_real = idx_salida_programada
        if pd.notna(atr_entrada) and atr_entrada > 0:
            for j in range(idx + 1, idx_salida_programada + 1):
                retorno_acum = (close.iloc[j] - precio_entrada) / precio_entrada
                umbral_stop = -stop_atr * (atr_entrada / precio_entrada)
                if retorno_acum < umbral_stop:
                    idx_salida_real = j
                    break

        exits.iloc[idx_salida_real] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits