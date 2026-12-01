import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reversión del spread audusd-usdcad invertido por dislocación del dólar-
# materia prima, con ancla de cociente largo.
#
# Instrumentos: df_a = audusd, df_b = usdcad (en ese orden, según el enunciado
# "Instrumentos: audusd, usdcad").
#
# Spread:  s = log(close_audusd) - log(1/close_usdcad)
#            = log(close_audusd) + log(close_usdcad)
# Esto cancela en buena medida el driver común dólar/materias primas y deja
# el componente idiosincrático AUD vs CAD. El ancla es una media/desviación
# de largo plazo (varios meses) para evitar el fallo del z-score sobre
# ventana corta no estacionaria.
#
# "Largo del spread" (según CONTRATO del motor) = comprar A (audusd) y vender
# B (usdcad) simultáneamente, nocional igual. "Corto del spread" es lo
# contrario. Las señales describen el spread, no cada pata por separado.
# ---------------------------------------------------------------------------

# Nº de barras que representan "un día completo" en timeframe 2h (24h/2h).
# Es una constante estructural del timeframe declarado (2h), no un parámetro
# libre: no cambia la naturaleza de la confirmación, sólo su escala temporal.
_DIA_LAG_BARRAS = 12

PARAM_SPACE = {
    "ventana_ancla": (300, 1800, "int"),   # ancla de largo plazo (varios meses)
    "z_in": (1.0, 3.0, "float"),           # dislocación mínima para entrar
    "z_out": (0.1, 1.2, "float"),          # vuelta a banda interior -> salida
    "z_stop": (2.5, 5.0, "float"),         # ampliación adversa -> salida
    "hold_max": (10, 200, "int"),          # nº máximo de barras en posición
}


def _alinear(df_a, df_b):
    """Alinea las dos series por índice temporal común, orden cronológico."""
    idx = df_a.index.intersection(df_b.index).sort_values()
    a = df_a.loc[idx]
    b = df_b.loc[idx]
    return idx, a, b


def indicators(df_a, df_b, ventana_ancla, z_in, z_out, z_stop, hold_max):
    """
    Valores continuos intermedios del par audusd/usdcad:
      - spread: s = log(close_audusd) + log(close_usdcad)
      - media_ancla, dispersion_ancla: SMA y desviación estándar de s sobre
        una ventana larga (n_anchor), calculadas únicamente con datos hasta
        la barra actual (rolling, sin center=True).
      - z: dislocación estandarizada respecto al ancla de largo plazo.
      - delta_dia: variación del spread en la última "jornada" completa
        (s actual menos s hace _DIA_LAG_BARRAS barras cerradas), usada para
        confirmar que la dislocación es reciente y no deriva acumulada.
    """
    idx, a, b = _alinear(df_a, df_b)

    spread = np.log(a["close"]) + np.log(b["close"])
    spread.name = "spread"

    media_ancla = spread.rolling(window=ventana_ancla, min_periods=ventana_ancla).mean()
    dispersion_ancla = spread.rolling(window=ventana_ancla, min_periods=ventana_ancla).std()

    z = (spread - media_ancla) / dispersion_ancla
    z = z.replace([np.inf, -np.inf], np.nan)

    delta_dia = spread - spread.shift(_DIA_LAG_BARRAS)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_ancla": media_ancla,
            "dispersion_ancla": dispersion_ancla,
            "z": z,
            "delta_dia": delta_dia,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana_ancla, z_in, z_out, z_stop, hold_max):
    """
    Largo del spread (comprar audusd, vender usdcad):
      entra cuando z < -z_in y la variación del último día (delta_dia) tiene
      el mismo signo (negativo) que la dislocación, confirmando que el
      desplazamiento es reciente.
    Corto del spread (vender audusd, comprar usdcad): condición simétrica.

    Salida (de la posición abierta, larga o corta):
      - |z| < z_out (vuelta a la banda interior), o
      - hold_max barras mantenidas, o
      - ampliación adversa: |z| > z_stop en el mismo sentido de la posición.

    La lógica se recorre barra a barra, de forma estrictamente causal, para
    poder aplicar la regla de tiempo máximo en posición sin usar información
    futura.
    """
    ind = indicators(df_a, df_b, ventana_ancla, z_in, z_out, z_stop, hold_max)
    idx = ind.index
    z = ind["z"].to_numpy()
    delta_dia = ind["delta_dia"].to_numpy()
    n = len(idx)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0       # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z[i]
        di = delta_dia[i]

        if np.isnan(zi) or np.isnan(di):
            continue

        if posicion == 0:
            if zi < -z_in and di < 0.0:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_in and di > 0.0:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0

        elif posicion == 1:
            barras_en_pos += 1
            if (abs(zi) < z_out) or (barras_en_pos >= hold_max) or (zi < -z_stop):
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            if (abs(zi) < z_out) or (barras_en_pos >= hold_max) or (zi > z_stop):
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    # Alinear con el marco original de A (audusd), rellenando con False donde
    # no hubiera datos comunes con B.
    entradas_largo = entradas_largo.reindex(df_a.index, fill_value=False)
    salidas_largo = salidas_largo.reindex(df_a.index, fill_value=False)
    entradas_corto = entradas_corto.reindex(df_a.index, fill_value=False)
    salidas_corto = salidas_corto.reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto