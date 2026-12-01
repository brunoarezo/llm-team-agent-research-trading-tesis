import pandas as pd
import numpy as np

PARAM_SPACE = {
    "tendencia_n": (20, 120, "int"),
    "caida_atr": (0.5, 3.0, "float"),
    "k_barras": (2, 12, "int"),
    "objetivo_atr": (0.3, 2.0, "float"),
    "stop_atr": (0.3, 2.5, "float"),
}


def _atr(df, n=24):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def _en_ventana(hora, hora_ini=23, hora_fin=5):
    # ventana nocturna que puede cruzar medianoche
    if hora_ini <= hora_fin:
        return (hora >= hora_ini) & (hora < hora_fin)
    return (hora >= hora_ini) | (hora < hora_fin)


def indicators(df, tendencia_n, caida_atr, k_barras, objetivo_atr, stop_atr):
    close = df["close"]
    sma_tendencia = close.rolling(tendencia_n, min_periods=tendencia_n).mean()
    atr24 = _atr(df, 24)

    hora_ini, hora_fin = 23, 5
    hora_apertura = df.index.hour
    en_ventana = pd.Series(
        _en_ventana(hora_apertura, hora_ini, hora_fin), index=df.index
    )

    # retorno acumulado de las ultimas k barras (usando solo cierres pasados/actual)
    retorno_k = close / close.shift(k_barras) - 1.0

    umbral_dislocacion = -caida_atr * (atr24 / close.shift(k_barras).replace(0, np.nan))

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["atr24"] = atr24
    out["en_ventana"] = en_ventana.astype(float)
    out["retorno_k"] = retorno_k
    out["umbral_dislocacion"] = umbral_dislocacion
    out["tendencia_alcista"] = (close > sma_tendencia).astype(float)
    return out


def generate_signals(df, tendencia_n, caida_atr, k_barras, objetivo_atr, stop_atr):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    ind = indicators(df, tendencia_n, caida_atr, k_barras, objetivo_atr, stop_atr)

    hora_apertura = df.index.hour
    hora_salida = 9

    tendencia_ok = close > ind["sma_tendencia"]
    ventana_ok = ind["en_ventana"] > 0.5
    dislocacion_ok = ind["retorno_k"] < ind["umbral_dislocacion"]

    senal_bruta = tendencia_ok & ventana_ok & dislocacion_ok & ind["sma_tendencia"].notna() & ind["atr24"].notna()

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    precio_entrada = np.nan
    minimo_entrada = np.nan
    atr_entrada = np.nan
    ya_entro_esta_noche = False
    hora_prev = None

    idx = df.index
    senal_arr = senal_bruta.values
    close_arr = close.values
    low_arr = low.values
    high_arr = high.values
    atr_arr = ind["atr24"].values
    hora_arr = np.asarray(hora_apertura)

    for i in range(n):
        hora_actual = hora_arr[i]

        # reinicia el contador de "una entrada por noche" cuando salimos de la ventana
        dentro_ventana_actual = _en_ventana(hora_actual, 23, 5)
        if not dentro_ventana_actual:
            ya_entro_esta_noche = False

        if en_posicion:
            objetivo = precio_entrada + objetivo_atr * atr_entrada
            stop = minimo_entrada - stop_atr * atr_entrada
            salir_hora = hora_actual >= hora_salida and (
                hora_prev is None or hora_prev < hora_salida or dentro_ventana_actual is False and hora_prev >= hora_salida
            )
            # condicion de hora simplificada: primera barra cuya hora >= hora_salida
            salir_por_hora = hora_actual >= hora_salida
            salir_por_objetivo = close_arr[i] >= objetivo
            salir_por_stop = close_arr[i] <= stop

            if salir_por_hora or salir_por_objetivo or salir_por_stop:
                salidas.iloc[i] = True
                en_posicion = False
                precio_entrada = np.nan
                minimo_entrada = np.nan
                atr_entrada = np.nan
        else:
            if senal_arr[i] and not ya_entro_esta_noche:
                entradas.iloc[i] = True
                en_posicion = True
                precio_entrada = close_arr[i]
                minimo_entrada = low_arr[i]
                atr_entrada = atr_arr[i]
                ya_entro_esta_noche = True

        hora_prev = hora_actual

    return entradas, salidas