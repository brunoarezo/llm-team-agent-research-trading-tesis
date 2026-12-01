import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_media": (10, 40, "int"),
    "mult_rango": (1.0, 4.0, "float"),
    "hold_bars": (2, 20, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _atr(df, periodo=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, ventana_media, mult_rango, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    atr14 = _atr(df, 14)
    media_close = close.rolling(ventana_media, min_periods=ventana_media).mean()
    rango_barra = high - low
    max_ventana = high.rolling(ventana_media, min_periods=ventana_media).max()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    es_lunes_o_martes = dow.isin([0, 1])

    # condiciones evaluadas sobre la barra PREVIA ya cerrada
    close_prev = close.shift(1)
    media_prev = media_close.shift(1)
    rango_prev = rango_barra.shift(1)
    atr_prev = atr14.shift(1)

    cond_absorcion = (close_prev < media_prev).astype(float)
    cond_sin_shock = (rango_prev <= mult_rango * atr_prev).astype(float)

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["media_close"] = media_close
    out["rango_barra"] = rango_barra
    out["max_ventana"] = max_ventana
    out["es_lunes_o_martes"] = es_lunes_o_martes.astype(float)
    out["cond_absorcion"] = cond_absorcion
    out["cond_sin_shock"] = cond_sin_shock
    out["close_prev"] = close_prev
    out["media_prev"] = media_prev
    out["rango_prev"] = rango_prev
    out["atr_prev"] = atr_prev

    return out


def generate_signals(df, ventana_media, mult_rango, hold_bars, stop_atr):
    close = df["close"]
    ind = indicators(df, ventana_media, mult_rango, hold_bars, stop_atr)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    es_lunes_o_martes = dow.isin([0, 1])

    # primera barra de la sesion = cambio de dia respecto a la barra anterior
    dia = pd.Series(df.index.normalize(), index=df.index)
    primera_barra_sesion = dia != dia.shift(1)
    primera_barra_sesion.iloc[0] = False

    cond_absorcion = ind["cond_absorcion"] == 1.0
    cond_sin_shock = ind["cond_sin_shock"] == 1.0
    datos_validos = (
        ind["media_prev"].notna()
        & ind["atr_prev"].notna()
        & ind["close_prev"].notna()
        & ind["rango_prev"].notna()
    )

    entradas = (
        primera_barra_sesion
        & es_lunes_o_martes
        & cond_absorcion
        & cond_sin_shock
        & datos_validos
    ).fillna(False)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    idx_entradas = np.flatnonzero(entradas.to_numpy())
    close_vals = close.to_numpy()
    max_ventana_vals = ind["max_ventana"].to_numpy()
    atr_vals = ind["atr14"].to_numpy()

    for i in idx_entradas:
        precio_entrada = close_vals[i]
        atr_en_entrada = atr_vals[i]
        limite_tiempo = min(i + hold_bars, n - 1)

        salida_idx = limite_tiempo
        for j in range(i + 1, limite_tiempo + 1):
            nuevo_maximo = (
                not np.isnan(max_ventana_vals[j])
                and close_vals[j] >= max_ventana_vals[j]
            )
            stop_tocado = (
                not np.isnan(atr_en_entrada)
                and close_vals[j] <= precio_entrada - stop_atr * atr_en_entrada
            )
            if nuevo_maximo or stop_tocado:
                salida_idx = j
                break

        salidas.iloc[salida_idx] = True

    return entradas, salidas