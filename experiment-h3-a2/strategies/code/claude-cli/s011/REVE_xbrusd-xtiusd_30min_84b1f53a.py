import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_entrada": (0.5, 3.0, "float"),
    "k_salida": (0.0, 1.0, "float"),
    "atr_periodo": (5, 30, "int"),
    "max_hold_bars": (10, 200, "int"),
}


def _sesion_id(index):
    # Cada sesión es un día natural en 30min: agrupamos por fecha.
    return pd.Series(index.date, index=index)


def _true_range_spread(spread):
    # ATR aplicado sobre una serie sintética (el spread), tratando el propio
    # spread como "close" y usando |delta| como rango verdadero.
    prev = spread.shift(1)
    return (spread - prev).abs()


def _prev_session_stats(spread, sesion, atr_periodo):
    # Para cada barra, calculamos media_prev y ATR_prev usando SOLO datos
    # de la sesión anterior ya cerrada (nunca la sesión en curso).
    tr = _true_range_spread(spread)

    df_tmp = pd.DataFrame({"spread": spread, "sesion": sesion, "tr": tr})

    media_por_sesion = df_tmp.groupby("sesion")["spread"].mean()
    atr_por_sesion = df_tmp.groupby("sesion")["tr"].apply(
        lambda s: s.rolling(atr_periodo, min_periods=1).mean().iloc[-1]
    )

    sesiones_unicas = sesion.drop_duplicates().tolist()
    sesion_a_media_prev = {}
    sesion_a_atr_prev = {}
    for i, s in enumerate(sesiones_unicas):
        if i == 0:
            sesion_a_media_prev[s] = np.nan
            sesion_a_atr_prev[s] = np.nan
        else:
            s_prev = sesiones_unicas[i - 1]
            sesion_a_media_prev[s] = media_por_sesion.get(s_prev, np.nan)
            sesion_a_atr_prev[s] = atr_por_sesion.get(s_prev, np.nan)

    media_prev = sesion.map(sesion_a_media_prev)
    atr_prev = sesion.map(sesion_a_atr_prev)

    return media_prev, atr_prev


def indicators(df_a, df_b, k_entrada, k_salida, atr_periodo, max_hold_bars):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    sesion = _sesion_id(idx)

    media_prev, atr_prev = _prev_session_stats(spread, sesion, atr_periodo)

    banda_sup = media_prev + k_entrada * atr_prev
    banda_inf = media_prev - k_entrada * atr_prev

    banda_salida_sup = media_prev + k_salida * atr_prev
    banda_salida_inf = media_prev - k_salida * atr_prev

    out = pd.DataFrame(
        {
            "spread": spread,
            "sesion": pd.Series(sesion.values, index=idx),
            "media_prev": media_prev,
            "atr_prev": atr_prev,
            "banda_sup": banda_sup,
            "banda_inf": banda_inf,
            "banda_salida_sup": banda_salida_sup,
            "banda_salida_inf": banda_salida_inf,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, k_entrada, k_salida, atr_periodo, max_hold_bars):
    ind = indicators(df_a, df_b, k_entrada, k_salida, atr_periodo, max_hold_bars)
    idx = ind.index
    n = len(idx)

    spread = ind["spread"].values
    media_prev = ind["media_prev"].values
    banda_sup = ind["banda_sup"].values
    banda_inf = ind["banda_inf"].values
    banda_salida_sup = ind["banda_salida_sup"].values
    banda_salida_inf = ind["banda_salida_inf"].values

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        s = spread[i]
        mp = media_prev[i]
        bs = banda_sup[i]
        bi = banda_inf[i]
        bss = banda_salida_sup[i]
        bsi = banda_salida_inf[i]

        valido = not (np.isnan(mp) or np.isnan(bs) or np.isnan(bi))

        if posicion == 0:
            if valido and s < bi:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif valido and s > bs:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            reversion = valido and s >= bsi and s <= bss
            tiempo_agotado = barras_en_pos >= max_hold_bars
            if reversion or tiempo_agotado or not valido:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            reversion = valido and s >= bsi and s <= bss
            tiempo_agotado = barras_en_pos >= max_hold_bars
            if reversion or tiempo_agotado or not valido:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto