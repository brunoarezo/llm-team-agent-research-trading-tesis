import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reversión del spread NDX / SP500 (1h), limitada a la sesión de contado EE.UU.
#
# Instrumentos: df_a = ndx, df_b = sp500
#
# s_t   = log(close_ndx) - log(close_sp500)
# z_t   = (s_t - media_movil(s, ventana)) / desv_tipica_movil(s, ventana)
#
# Largo del spread  (largo ndx / corto sp500) cuando z < -umbral_z dentro de
#   la franja horaria [hora_ini, hora_ini + ventana_horas) de la sesión.
# Corto del spread   (corto ndx / largo sp500) cuando z > +umbral_z en la
#   misma franja.
#
# Salida cuando z cruza 0, cuando la barra sale de la franja horaria, o tras
# hold_max barras desde la entrada.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (20, 200, "int"),       # lookback para media/desv. del spread
    "umbral_z": (1.0, 3.0, "float"),   # umbral de entrada en desv. típicas
    "hold_max": (2, 20, "int"),        # barras máximas en posición
    "hora_ini": (6, 16, "int"),        # hora de inicio de la franja de contado
    "ventana_horas": (2, 10, "int"),   # ancho de la franja horaria (horas)
}


def _spread_z(df_a, df_b, ventana):
    """Alinea las dos series y calcula spread, media móvil, desv. y z-score."""
    idx = df_a.index.intersection(df_b.index)
    idx = idx.sort_values()

    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    return idx, spread, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z, hold_max, hora_ini, ventana_horas):
    idx, spread, media, desv, z = _spread_z(df_a, df_b, ventana)

    hora = pd.Series(idx.hour, index=idx)
    hora_fin = hora_ini + ventana_horas
    en_sesion = (hora >= hora_ini) & (hora < hora_fin)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media,
            "desv_spread": desv,
            "z": z,
            "hora": hora,
            "en_sesion": en_sesion.astype(int),
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, hold_max, hora_ini, ventana_horas):
    ind = indicators(df_a, df_b, ventana, umbral_z, hold_max, hora_ini, ventana_horas)
    idx = ind.index
    z = ind["z"]
    en_sesion = ind["en_sesion"].astype(bool)

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    sesion_vals = en_sesion.to_numpy()

    posicion = 0  # 0 = plana, 1 = larga de spread, -1 = corta de spread
    barras_en_posicion = 0

    for i in range(n):
        zi = z_vals[i]
        sesion_i = sesion_vals[i]

        if posicion == 0:
            if np.isnan(zi):
                continue
            if sesion_i and zi < -umbral_z:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif sesion_i and zi > umbral_z:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            cruzo_cero = (not np.isnan(zi)) and (
                (posicion == 1 and zi >= 0.0) or (posicion == -1 and zi <= 0.0)
            )
            fuera_sesion = not sesion_i
            hold_agotado = barras_en_posicion >= hold_max

            if cruzo_cero or fuera_sesion or hold_agotado:
                if posicion == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto