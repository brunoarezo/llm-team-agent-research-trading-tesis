import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ventana": (30, 200, "int"),
    "pct_expansion": (0.70, 0.95, "float"),
    "n_impulso": (2, 15, "int"),
    "hold_max": (2, 20, "int"),
    "sl_atr": (1.0, 4.0, "float"),
}


def _rolling_percentile(v):
    # percentil (0-1) del ultimo valor de la ventana dentro de esa misma ventana
    x = v[-1]
    return (v < x).sum() / (len(v) - 1) if len(v) > 1 else np.nan


def indicators(df, n_ventana, pct_expansion, n_impulso, hold_max, sl_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango_norm = (high - low) / close

    pct_rango = rango_norm.rolling(n_ventana, min_periods=n_ventana).apply(
        _rolling_percentile, raw=True
    )

    mediana_rango = rango_norm.rolling(n_ventana, min_periods=n_ventana).median()

    tercio_inferior = low + (high - low) / 3.0
    posicion_cierre = close < tercio_inferior

    retorno_impulso = close.pct_change(n_impulso)

    tr = pd.concat(
        [
            (high - low),
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_ventana, min_periods=n_ventana).mean()

    out = pd.DataFrame(index=df.index)
    out["rango_norm"] = rango_norm
    out["pct_rango"] = pct_rango
    out["mediana_rango"] = mediana_rango
    out["posicion_cierre"] = posicion_cierre.astype(float)
    out["retorno_impulso"] = retorno_impulso
    out["atr"] = atr
    return out


def generate_signals(df, n_ventana, pct_expansion, n_impulso, hold_max, sl_atr):
    ind = indicators(df, n_ventana, pct_expansion, n_impulso, hold_max, sl_atr)
    close = df["close"]

    cond_expansion = ind["pct_rango"] > pct_expansion
    cond_panico = ind["posicion_cierre"] > 0.5
    cond_caida = ind["retorno_impulso"] < 0

    señal_entrada_bruta = cond_expansion & cond_panico & cond_caida
    señal_entrada_bruta = señal_entrada_bruta.fillna(False)

    cond_normalizacion = ind["rango_norm"] < ind["mediana_rango"]
    cond_normalizacion = cond_normalizacion.fillna(False)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    precio_entrada = np.nan
    atr_entrada = np.nan

    entrada_valida = señal_entrada_bruta.values
    normalizacion_valida = cond_normalizacion.values
    close_v = close.values
    atr_v = ind["atr"].values

    for i in range(n):
        if not en_posicion:
            if entrada_valida[i]:
                entradas.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
                precio_entrada = close_v[i]
                atr_entrada = atr_v[i]
        else:
            barras_en_posicion += 1
            stop_loss = (
                not np.isnan(atr_entrada)
                and close_v[i] < precio_entrada - sl_atr * atr_entrada
            )
            salir = (
                normalizacion_valida[i]
                or barras_en_posicion >= hold_max
                or stop_loss
            )
            if salir:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
                precio_entrada = np.nan
                atr_entrada = np.nan

    return entradas, salidas