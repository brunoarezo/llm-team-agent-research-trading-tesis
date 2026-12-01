import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_min": (10, 20, "int"),
    "umbral_caida": (0.3, 2.5, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (3, 20, "int"),
    "salida_atr": (0.5, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, hora_min, umbral_caida, atr_n, hold_bars, salida_atr):
    tr = _true_range(df)
    # ATR diario previo: se aproxima con un ATR sobre barras de 2h multiplicado
    # por el número de barras que caben en una sesión de 24h, y se usa el
    # valor del ATR ya cerrado en la barra anterior (sin mirar la barra actual).
    barras_por_dia = max(1, int(round(24 / 2)))
    atr_intradia = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_diario_prev = (atr_intradia * np.sqrt(barras_por_dia)).shift(1)

    dow = df.index.dayofweek  # viernes = 4
    hour = df.index.hour

    es_viernes = pd.Series(dow == 4, index=df.index)
    es_ventana_hora = pd.Series(hour >= hora_min, index=df.index)

    # Retorno acumulado del viernes hasta el cierre de la barra actual,
    # calculado solo con barras ya cerradas del mismo día viernes.
    dia_id = df.index.normalize()
    apertura_dia = df.groupby(dia_id)["open"].transform("first")
    ret_acumulado_viernes = (df["close"] - apertura_dia) / apertura_dia

    caida_umbral = -umbral_caida * atr_diario_prev / apertura_dia

    out = pd.DataFrame(index=df.index)
    out["atr_diario_prev"] = atr_diario_prev
    out["es_viernes"] = es_viernes.astype(float)
    out["es_ventana_hora"] = es_ventana_hora.astype(float)
    out["ret_acumulado_viernes"] = ret_acumulado_viernes
    out["caida_umbral"] = caida_umbral
    return out


def generate_signals(df, hora_min, umbral_caida, atr_n, hold_bars, salida_atr):
    ind = indicators(df, hora_min, umbral_caida, atr_n, hold_bars, salida_atr)

    condicion_entrada = (
        (ind["es_viernes"] > 0.5)
        & (ind["es_ventana_hora"] > 0.5)
        & (ind["ret_acumulado_viernes"] < ind["caida_umbral"])
        & ind["atr_diario_prev"].notna()
    )

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    close = df["close"].values
    high = df["high"].values
    cond = condicion_entrada.values
    atr_prev = ind["atr_diario_prev"].values

    en_posicion = False
    barras_desde_entrada = 0
    precio_entrada_close = np.nan
    nivel_salida_precio = np.nan

    for i in range(n):
        if not en_posicion:
            if cond[i]:
                entradas.iloc[i] = True
                en_posicion = True
                barras_desde_entrada = 0
                precio_entrada_close = close[i]
                nivel_salida_precio = precio_entrada_close + salida_atr * atr_prev[i]
        else:
            barras_desde_entrada += 1
            salir_por_precio = high[i] >= nivel_salida_precio
            salir_por_tiempo = barras_desde_entrada >= hold_bars
            if salir_por_precio or salir_por_tiempo:
                salidas.iloc[i] = True
                en_posicion = False
                barras_desde_entrada = 0
                precio_entrada_close = np.nan
                nivel_salida_precio = np.nan

    return entradas, salidas