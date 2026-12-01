import pandas as pd
import numpy as np

# Estrategia de PAR: momentum de spread log(gdaxi) - log(ni225)
#
# Idea: cuando el spread lleva varias barras ensanchándose en una dirección
# (momentum > 0 respecto a "ventana_momentum" barras atrás) y además está por
# encima de su propia media de "ventana_media" barras, se asume flujo de
# asignación regional sostenido -> largo el spread (largo gdaxi / corto ni225).
# Condición simétrica para el spread caro -> corto el spread.
#
# Salida: cruce del spread con su media rápida de "ventana_salida" barras en
# contra de la posición abierta.
#
# Corrección del intento anterior: cuando el spread gira directamente de una
# dirección a la contraria sin pasar antes por la señal de salida "normal"
# (cruce de la media rápida), la operación abierta quedaría sin poder
# cerrarse a tiempo. Para evitarlo, la señal de salida de cada lado incluye
# también el disparo de la entrada contraria: así la salida de la posición
# abierta se emite EN LA MISMA BARRA (o antes) en que se activaría la entrada
# opuesta, nunca después.

PARAM_SPACE = {
    "ventana_momentum": (20, 100, "int"),
    "ventana_media": (20, 100, "int"),
    "ventana_salida": (8, 32, "int"),
}


def _spread_y_medias(df_a, df_b, ventana_momentum, ventana_media, ventana_salida):
    # Solo barras con timestamp común y ya cerradas en ambas series.
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]

    s = np.log(close_a) - np.log(close_b)
    momentum = s - s.shift(ventana_momentum)
    media_entrada = s.rolling(ventana_media).mean()
    media_salida = s.rolling(ventana_salida).mean()

    return pd.DataFrame(
        {
            "spread": s,
            "momentum": momentum,
            "media_entrada": media_entrada,
            "media_salida": media_salida,
        },
        index=common_idx,
    )


def indicators(df_a, df_b, ventana_momentum, ventana_media, ventana_salida):
    return _spread_y_medias(df_a, df_b, ventana_momentum, ventana_media, ventana_salida)


def generate_signals(df_a, df_b, ventana_momentum, ventana_media, ventana_salida):
    ind = indicators(df_a, df_b, ventana_momentum, ventana_media, ventana_salida)

    s = ind["spread"]
    momentum = ind["momentum"]
    media_entrada = ind["media_entrada"]
    media_salida = ind["media_salida"]

    s_prev = s.shift(1)
    media_salida_prev = media_salida.shift(1)

    # Spread barato / caro (mutuamente excluyentes por construcción: momentum
    # no puede ser a la vez > 0 y < 0).
    cond_barato = (momentum > 0) & (s > media_entrada)
    cond_caro = (momentum < 0) & (s < media_entrada)

    entrada_largo = cond_barato & ~cond_caro
    entrada_corto = cond_caro & ~cond_barato

    # Cruces del spread con su media rápida, en contra de cada dirección.
    cruce_abajo = (s_prev >= media_salida_prev) & (s < media_salida)
    cruce_arriba = (s_prev <= media_salida_prev) & (s > media_salida)

    # La salida de un lado se emite también cuando se activa la entrada del
    # lado contrario, garantizando que el giro directo sea ejecutable: la
    # posición abierta recibe su señal de cierre en la misma barra (o antes)
    # en que se dispararía la entrada opuesta.
    salida_largo = cruce_abajo | entrada_corto
    salida_corto = cruce_arriba | entrada_largo

    valido = (
        s.notna()
        & momentum.notna()
        & media_entrada.notna()
        & media_salida.notna()
        & s_prev.notna()
        & media_salida_prev.notna()
    )

    entrada_largo = (entrada_largo & valido).reindex(df_a.index, fill_value=False)
    entrada_corto = (entrada_corto & valido).reindex(df_a.index, fill_value=False)
    salida_largo = (salida_largo & valido).reindex(df_a.index, fill_value=False)
    salida_corto = (salida_corto & valido).reindex(df_a.index, fill_value=False)

    return entrada_largo, salida_largo, entrada_corto, salida_corto