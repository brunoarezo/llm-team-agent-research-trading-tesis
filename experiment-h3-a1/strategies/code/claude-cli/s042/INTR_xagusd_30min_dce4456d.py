import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_barras": (4, 12, "int"),
    "umbral_ret": (0.05, 0.60, "float"),
    "hold_bars": (2, 16, "int"),
    "lookback_tramos": (15, 80, "int"),
}


def _session_return_and_range(df, n_barras):
    """Retorno acumulado y rango del tramo asiático de n_barras barras,
    materializado únicamente en la barra que cierra el tramo (la n_barras-ésima)."""
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    idx = np.arange(len(df))
    pos_in_tramo = idx % n_barras  # 0 == primera barra del tramo

    open_tramo = open_.where(pos_in_tramo == 0).ffill()
    ret_acum = (close / open_tramo - 1.0) * 100.0

    high_tramo = high.groupby(idx // n_barras).cummax()
    low_tramo = low.groupby(idx // n_barras).cummin()
    rango_tramo = (high_tramo / low_tramo - 1.0) * 100.0

    es_cierre_tramo = pos_in_tramo == (n_barras - 1)

    ret_asia = ret_acum.where(es_cierre_tramo)
    rango_asia = rango_tramo.where(es_cierre_tramo)

    return ret_asia, rango_asia, es_cierre_tramo


def indicators(df, n_barras, umbral_ret, hold_bars, lookback_tramos):
    ret_asia, rango_asia, es_cierre = _session_return_and_range(df, n_barras)

    # Serie de rango de tramo, solo con valor en el cierre de cada tramo,
    # propagada hacia adelante para poder compararla en tiempo real.
    rango_asia_ffill = rango_asia.ffill()
    ret_asia_ffill = ret_asia.ffill()

    # Mediana de los últimos lookback_tramos rangos de tramo YA CERRADOS
    # (excluyendo el tramo actual, para no usar información futura).
    rango_solo_cierres = rango_asia.dropna()
    mediana_rango_cierres = rango_solo_cierres.rolling(
        lookback_tramos, min_periods=max(5, lookback_tramos // 3)
    ).median()
    # Se desplaza una posición para que en el cierre del tramo actual la
    # mediana refleje solo tramos anteriores.
    mediana_rango_cierres_prev = mediana_rango_cierres.shift(1)
    mediana_rango = mediana_rango_cierres_prev.reindex(df.index).ffill()

    out = pd.DataFrame(index=df.index)
    out["ret_asia"] = ret_asia_ffill
    out["rango_asia"] = rango_asia_ffill
    out["mediana_rango_asia"] = mediana_rango
    out["es_cierre_tramo"] = es_cierre.astype(float)
    return out


def generate_signals(df, n_barras, umbral_ret, hold_bars, lookback_tramos):
    ind = indicators(df, n_barras, umbral_ret, hold_bars, lookback_tramos)

    es_cierre = ind["es_cierre_tramo"] == 1.0
    ret_asia = ind["ret_asia"]
    rango_asia = ind["rango_asia"]
    mediana_rango = ind["mediana_rango_asia"]

    condicion_arrastre = (
        es_cierre
        & (ret_asia > umbral_ret)
        & (rango_asia > mediana_rango)
        & mediana_rango.notna()
    )

    # La entrada se dispara en la barra SIGUIENTE al cierre del tramo asiático.
    entries = condicion_arrastre.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"].to_numpy()
    entries_arr = entries.to_numpy()

    entry_price = np.nan
    barras_en_pos = 0
    en_posicion = False

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            ret_desde_entrada = (close[i] / entry_price - 1.0) * 100.0
            revierte = ret_desde_entrada < -umbral_ret
            tiempo_cumplido = barras_en_pos >= hold_bars
            if revierte or tiempo_cumplido:
                exits.iloc[i] = True
                en_posicion = False
                entry_price = np.nan
                barras_en_pos = 0

        if not en_posicion and entries_arr[i]:
            en_posicion = True
            entry_price = close[i]
            barras_en_pos = 0

    return entries, exits