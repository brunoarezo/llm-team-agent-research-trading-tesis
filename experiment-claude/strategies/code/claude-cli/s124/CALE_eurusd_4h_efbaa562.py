import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (0.1, 2.0, "float"),
    "ma_filtro": (10, 100, "int"),
    "salida_barras": (3, 12, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_periodo": (10, 40, "int"),
}


def _base_series(df, ma_filtro, atr_periodo):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # True Range / ATR usando solo información hasta la barra actual (prev_close es pasado).
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()
    atr_pct = atr / close  # ATR relativo, expresado en la misma escala que un retorno log

    media_filtro = close.rolling(ma_filtro, min_periods=ma_filtro).mean()

    idx_hour = df.index.hour
    idx_dow = df.index.dayofweek  # 0 = lunes, 4 = viernes

    # Barra de cierre del día: la última barra de 4h (00,04,08,12,16,20 -> hour==20).
    # Se define por el propio timestamp de la barra, información contemporánea, no futura.
    es_cierre_dia = pd.Series(idx_hour == 20, index=df.index)
    es_cierre_lunes = es_cierre_dia & pd.Series(idx_dow == 0, index=df.index)
    es_cierre_viernes = es_cierre_dia & pd.Series(idx_dow == 4, index=df.index)

    # Cierre del viernes anterior: se marca solo en las barras de cierre de viernes
    # y se propaga hacia adelante con ffill (usa solo información pasada, nunca futura).
    cierre_viernes_marcado = close.where(es_cierre_viernes)
    cierre_viernes_ffill = cierre_viernes_marcado.ffill()

    retorno_lunes = np.log(close / cierre_viernes_ffill)

    return {
        "close": close,
        "atr": atr,
        "atr_pct": atr_pct,
        "media_filtro": media_filtro,
        "es_cierre_lunes": es_cierre_lunes,
        "cierre_viernes_ffill": cierre_viernes_ffill,
        "retorno_lunes": retorno_lunes,
    }


def indicators(df, umbral_ret, ma_filtro, salida_barras, stop_atr, atr_periodo):
    s = _base_series(df, ma_filtro, atr_periodo)

    debilidad_umbral = -umbral_ret * s["atr_pct"]
    condicion_debilidad = (s["retorno_lunes"] < debilidad_umbral).astype(float)
    filtro_tendencia = (s["close"] > s["media_filtro"]).astype(float)

    out = pd.DataFrame(index=df.index)
    out["atr"] = s["atr"]
    out["atr_pct"] = s["atr_pct"]
    out["media_filtro"] = s["media_filtro"]
    out["cierre_viernes_ffill"] = s["cierre_viernes_ffill"]
    out["retorno_lunes"] = s["retorno_lunes"]
    out["debilidad_umbral"] = debilidad_umbral
    out["condicion_debilidad"] = condicion_debilidad
    out["filtro_tendencia"] = filtro_tendencia
    out["es_cierre_lunes"] = s["es_cierre_lunes"].astype(float)
    return out


def generate_signals(df, umbral_ret, ma_filtro, salida_barras, stop_atr, atr_periodo):
    s = _base_series(df, ma_filtro, atr_periodo)
    close = s["close"]
    atr_pct = s["atr_pct"]

    condicion_debilidad = s["retorno_lunes"] < (-umbral_ret * atr_pct)
    filtro_tendencia = close > s["media_filtro"]

    entradas_candidatas = (s["es_cierre_lunes"] & condicion_debilidad & filtro_tendencia).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    atr_pct_vals = atr_pct.to_numpy()
    cand_vals = entradas_candidatas.to_numpy()

    in_position = False
    entry_price = np.nan
    entry_atr_pct = np.nan
    bars_since_entry = 0

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        # 1) Gestionar salida de una posición abierta (solo usa datos hasta la barra i)
        if in_position:
            bars_since_entry += 1
            precio_actual = close_vals[i]
            if precio_actual > 0 and entry_price > 0:
                retorno_acumulado = np.log(precio_actual / entry_price)
            else:
                retorno_acumulado = 0.0

            stop_valido = not np.isnan(entry_atr_pct)
            stop_hit = stop_valido and (retorno_acumulado < -stop_atr * entry_atr_pct)
            tiempo_hit = bars_since_entry >= salida_barras

            if stop_hit or tiempo_hit:
                exits_arr[i] = True
                in_position = False

        # 2) Evaluar nueva entrada (solo si no hay posición abierta en este momento)
        if (not in_position) and cand_vals[i]:
            entries_arr[i] = True
            in_position = True
            entry_price = close_vals[i]
            entry_atr_pct = atr_pct_vals[i]
            bars_since_entry = 0

    entries[:] = entries_arr
    exits[:] = exits_arr

    return entries, exits