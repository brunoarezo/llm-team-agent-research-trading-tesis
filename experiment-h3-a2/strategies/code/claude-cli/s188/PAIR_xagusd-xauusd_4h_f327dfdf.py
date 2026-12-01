import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Reversion del spread XAGUSD-XAUUSD (4h) por z-score del diferencial de
# retornos acumulados con ancla corta.
#
# Idea: en vez de mirar el NIVEL del cociente plata/oro (no estacionario,
# arrastra la deriva estructural de la ratio en tendencias de meses), se mide
# el DIFERENCIAL DE RETORNOS ACUMULADOS sobre una ventana corta n_bar. Ese
# diferencial se reinicia en cada ventana (es un retorno, no un nivel) y por
# construccion no arrastra tendencia de largo plazo, por lo que su z-score es
# un candidato mucho mas estacionario para detectar sobrerreaccion temporal
# de la plata frente al oro.
#
# df_a -> xagusd (plata), df_b -> xauusd (oro), en el orden declarado en
# "Instrumentos: xagusd, xauusd".
# "Largo el spread" = comprar plata (A) y vender oro (B).
# "Corto el spread" = vender plata (A) y comprar oro (B).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "n_bar": (3, 30, "int"),        # barras para el retorno acumulado (12h a 5 dias en 4h)
    "beta_fija": (0.3, 2.5, "float"),  # beta fija del oro dentro del diferencial de retornos
    "z_win": (10, 150, "int"),      # ventana para media/desv. del diferencial (para el z-score)
    "z_entrada": (1.0, 3.5, "float"),  # umbral de entrada en desviaciones estandar
    "z_salida": (0.1, 1.5, "float"),   # umbral de salida en desviaciones estandar (|z| <= z_salida)
}

# Tope de barras en posicion, fijo (no es libre porque no aporta un grado de
# libertad adicional relevante para el edge; evita posiciones colgadas si el
# z-score no vuelve a cruzar z_salida).
HOLD_MAX_BARRAS = 60  # ~10 dias en timeframe 4h


def indicators(df_a, df_b, n_bar, beta_fija, z_win, z_entrada, z_salida):
    close_a = df_a["close"]  # xagusd (plata)
    close_b = df_b["close"]  # xauusd (oro)

    # Retornos logaritmicos acumulados sobre n_bar barras (usa solo pasado).
    r_plata = np.log(close_a / close_a.shift(n_bar))
    r_oro = np.log(close_b / close_b.shift(n_bar))

    # Diferencial de retornos acumulados con beta fija: estacionario por
    # construccion, no arrastra la deriva de nivel del cociente plata/oro.
    spread_d = r_plata - beta_fija * r_oro

    media = spread_d.rolling(window=z_win, min_periods=z_win).mean()
    desviacion = spread_d.rolling(window=z_win, min_periods=z_win).std()
    desviacion_segura = desviacion.replace(0.0, np.nan)

    zscore = (spread_d - media) / desviacion_segura

    out = pd.DataFrame(index=df_a.index)
    out["r_plata"] = r_plata
    out["r_oro"] = r_oro
    out["spread_d"] = spread_d
    out["media"] = media
    out["desviacion"] = desviacion
    out["zscore"] = zscore
    return out


def generate_signals(df_a, df_b, n_bar, beta_fija, z_win, z_entrada, z_salida):
    ind = indicators(df_a, df_b, n_bar, beta_fija, z_win, z_entrada, z_salida)
    z = ind["zscore"]
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0        # 0 = flat, 1 = largo el spread, -1 = corto el spread
    barras_en_pos = 0

    z_vals = z.to_numpy()

    for i in range(len(idx)):
        zi = z_vals[i]
        if math.isnan(zi):
            continue

        if posicion == 0:
            if zi < -z_entrada:
                entradas_largo.iat[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_entrada:
                entradas_corto.iat[i] = True
                posicion = -1
                barras_en_pos = 0

        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) <= z_salida or barras_en_pos >= HOLD_MAX_BARRAS:
                salidas_largo.iat[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) <= z_salida or barras_en_pos >= HOLD_MAX_BARRAS:
                salidas_corto.iat[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto