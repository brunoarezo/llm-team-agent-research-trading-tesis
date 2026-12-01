import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (100, 300, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "hold_max": (10, 120, "int"),
}


def _preparar_spread(df_a, df_b, ventana, umbral_z):
    """Alinea las dos patas y calcula el spread log y sus bandas, todo causal."""
    idx = df_a.index
    close_b = df_b["close"].reindex(idx).ffill()
    close_a = df_a["close"]

    log_a = np.log(close_a.astype(float))
    log_b = np.log(close_b.astype(float))
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std()

    banda_sup = media + umbral_z * sigma
    banda_inf = media - umbral_z * sigma

    out = pd.DataFrame(index=idx)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["sigma"] = sigma
    out["banda_sup"] = banda_sup
    out["banda_inf"] = banda_inf
    return out


def indicators(df_a, df_b, ventana, umbral_z, hold_max):
    # hold_max no interviene en el cálculo de los indicadores continuos,
    # solo en la lógica temporal de salida dentro de generate_signals.
    return _preparar_spread(df_a, df_b, ventana, umbral_z)


def generate_signals(df_a, df_b, ventana, umbral_z, hold_max):
    ind = _preparar_spread(df_a, df_b, ventana, umbral_z)
    idx = ind.index
    n = len(idx)

    spread = ind["spread"].to_numpy()
    media = ind["media"].to_numpy()
    banda_sup = ind["banda_sup"].to_numpy()
    banda_inf = ind["banda_inf"].to_numpy()

    entradas_largo = [False] * n
    salidas_largo = [False] * n
    entradas_corto = [False] * n
    salidas_corto = [False] * n

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        if i == 0:
            continue

        s_now = spread[i]
        s_prev = spread[i - 1]
        m_now = media[i]
        sup_now = banda_sup[i]
        inf_now = banda_inf[i]
        sup_prev = banda_sup[i - 1]
        inf_prev = banda_inf[i - 1]

        validos = not (
            np.isnan(s_now) or np.isnan(s_prev) or np.isnan(m_now)
            or np.isnan(sup_now) or np.isnan(inf_now)
            or np.isnan(sup_prev) or np.isnan(inf_prev)
        )
        if not validos:
            continue

        if posicion == 0:
            # spread barato: primer cruce por debajo de la banda inferior
            cruce_barato = (s_now < inf_now) and (s_prev >= inf_prev)
            # spread caro: primer cruce por encima de la banda superior
            cruce_caro = (s_now > sup_now) and (s_prev <= sup_prev)

            if cruce_barato and not cruce_caro:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif cruce_caro and not cruce_barato:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if posicion == 1:
                vuelve_a_media = s_now >= m_now
                por_tiempo = barras_en_posicion >= hold_max
                if vuelve_a_media or por_tiempo:
                    salidas_largo[i] = True
                    posicion = 0
                    barras_en_posicion = 0
            elif posicion == -1:
                vuelve_a_media = s_now <= m_now
                por_tiempo = barras_en_posicion >= hold_max
                if vuelve_a_media or por_tiempo:
                    salidas_corto[i] = True
                    posicion = 0
                    barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto