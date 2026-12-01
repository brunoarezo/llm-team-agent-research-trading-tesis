import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Reversion del spread audjpy / gbpjpy
#
# Ambos son cruces yen: comparten la pata JPY (misma sesion, mismo factor de
# apetito de riesgo) pero difieren en la pata base (AUD cubierto desde Asia,
# GBP cubierto desde Londres), lo que genera un desfase de ejecucion sobre un
# factor comun que se cierra cuando arbitra la sesion retrasada.
#
# Se normaliza el retorno acumulado de N barras de cada pata por su propia
# volatilidad de esa ventana (unidades de riesgo comparables), se construye
# el spread de esas dos series normalizadas y se opera su z-score.
#
# Se asume que el indice de los DataFrames esta en UTC (o en una zona horaria
# consistente para ambos instrumentos, ya que provienen de la misma fuente).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (20, 150, "int"),               # N barras para retorno/vol/z-score (razonable ~72, 3 dias en 1h)
    "umbral_z": (0.8, 2.5, "float"),            # umbral de entrada del z-score del spread (razonable ~1.5)
    "max_barras_en_posicion": (10, 80, "int"),  # salida forzosa por tiempo H (razonable ~36)
    "umbral_ruptura": (2.5, 6.0, "float"),      # |z| que indica ruptura estructural (razonable ~4.0)
}


def indicators(df_a, df_b, ventana, umbral_z, max_barras_en_posicion, umbral_ruptura):
    ret_a = df_a["close"].pct_change()
    ret_b = df_b["close"].pct_change()

    # retorno acumulado de N barras (causal: usa solo el valor de N barras atras)
    cumret_a = df_a["close"] / df_a["close"].shift(ventana) - 1.0
    cumret_b = df_b["close"] / df_b["close"].shift(ventana) - 1.0

    # volatilidad propia de cada pata sobre la misma ventana
    vol_a = ret_a.rolling(ventana).std()
    vol_b = ret_b.rolling(ventana).std()

    # retorno normalizado por su propia volatilidad -> unidades de riesgo comparables
    zret_a = cumret_a / vol_a
    zret_b = cumret_b / vol_b

    spread = zret_a - zret_b

    spread_media = spread.rolling(ventana).mean()
    spread_std = spread.rolling(ventana).std()

    z_spread = (spread - spread_media) / spread_std

    hour = pd.Series(df_a.index.hour, index=df_a.index)
    en_sesion = ((hour >= 7) & (hour < 21)).astype(float)  # Londres/NY, expuesto como 0/1

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["cumret_a"] = cumret_a
    out["cumret_b"] = cumret_b
    out["vol_a"] = vol_a
    out["vol_b"] = vol_b
    out["zret_a"] = zret_a
    out["zret_b"] = zret_b
    out["spread"] = spread
    out["spread_media"] = spread_media
    out["spread_std"] = spread_std
    out["z_spread"] = z_spread
    out["en_sesion"] = en_sesion

    return out


def generate_signals(df_a, df_b, ventana, umbral_z, max_barras_en_posicion, umbral_ruptura):
    ind = indicators(df_a, df_b, ventana, umbral_z, max_barras_en_posicion, umbral_ruptura)

    idx = df_a.index
    n = len(idx)

    z_vals = ind["z_spread"].to_numpy()
    en_sesion = ind["en_sesion"].to_numpy() > 0.5

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread (largo A / corto B), -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        if np.isnan(zi):
            continue

        exited = False

        if position == 1:
            bars_in_pos += 1
            if (zi >= 0.0) or (bars_in_pos >= max_barras_en_posicion) or (abs(zi) > umbral_ruptura):
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
                exited = True
        elif position == -1:
            bars_in_pos += 1
            if (zi <= 0.0) or (bars_in_pos >= max_barras_en_posicion) or (abs(zi) > umbral_ruptura):
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0
                exited = True

        if position == 0 and not exited and en_sesion[i]:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto