import numpy as np
import pandas as pd

# Estrategia de pares NDX / SP500 en 4h.
# Se opera el spread (log-cociente ndx/sp500): "largo" = largo ndx / corto sp500,
# "corto" = corto ndx / largo sp500. Solo se dispara cuando el z-score del
# log-cociente está extendido Y la barra que dispara tiene un rango real propio
# (aproximado sobre el propio log-cociente usando los OHLC de cada pata) muy por
# encima de su mediana reciente, exigiendo que la dislocación sea un movimiento
# real y no simple deriva de ruido intradía acumulado.

PARAM_SPACE = {
    "z_win": (30, 150, "int"),        # ventana para media/sigma del log-cociente y para la mediana de rango
    "z_entrada": (1.0, 3.0, "float"),  # umbral de z-score para abrir el spread
    "mult_rango": (1.0, 3.0, "float"), # cuántas veces la mediana de rango debe superar la barra que dispara
    "hold_max": (10, 120, "int"),      # barras máximas en posición antes de forzar salida
}


def _rango_intrabar_log(df_a, df_b, log_ratio):
    """Aproxima el rango 'verdadero' del log-cociente ndx/sp500 dentro de cada barra,
    usando los máximos y mínimos que el cociente pudo alcanzar según los OHLC de
    cada pata (no requiere datos futuros: todo son valores de la barra actual y
    el cierre previo)."""
    log_ratio_max = np.log(df_a["high"]) - np.log(df_b["low"])
    log_ratio_min = np.log(df_a["low"]) - np.log(df_b["high"])

    cierre_prev = log_ratio.shift(1)

    tr1 = log_ratio_max - log_ratio_min
    tr2 = (log_ratio_max - cierre_prev).abs()
    tr3 = (log_ratio_min - cierre_prev).abs()

    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return true_range


def indicators(df_a, df_b, z_win, z_entrada, mult_rango, hold_max):
    log_ratio = np.log(df_a["close"] / df_b["close"])

    media = log_ratio.rolling(z_win).mean()
    sigma = log_ratio.rolling(z_win).std()
    zscore = (log_ratio - media) / sigma.replace(0, np.nan)

    true_range = _rango_intrabar_log(df_a, df_b, log_ratio)
    # mediana de rango de las últimas z_win barras ANTERIORES a la actual
    mediana_rango = true_range.rolling(z_win).median().shift(1)

    ratio_dislocacion = true_range / mediana_rango.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media": media,
            "sigma": sigma,
            "zscore": zscore,
            "true_range": true_range,
            "mediana_rango": mediana_rango,
            "ratio_dislocacion": ratio_dislocacion,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_win, z_entrada, mult_rango, hold_max):
    ind = indicators(df_a, df_b, z_win, z_entrada, mult_rango, hold_max)

    zscore = ind["zscore"]
    true_range = ind["true_range"]
    mediana_rango = ind["mediana_rango"]

    idx = df_a.index
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(len(idx)):
        z = zscore.iloc[i]
        tr = true_range.iloc[i]
        mr = mediana_rango.iloc[i]

        if estado == 1:
            barras_en_pos += 1
            z_valido = not pd.isna(z)
            if (z_valido and z >= 0.0) or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                estado = 0
                barras_en_pos = 0
            continue

        if estado == -1:
            barras_en_pos += 1
            z_valido = not pd.isna(z)
            if (z_valido and z <= 0.0) or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0
            continue

        # estado == 0: buscar entrada
        if pd.isna(z) or pd.isna(tr) or pd.isna(mr) or mr == 0:
            continue

        condicion_rango = tr > (mult_rango * mr)

        if z < -z_entrada and condicion_rango:
            entradas_largo.iloc[i] = True
            estado = 1
            barras_en_pos = 0
        elif z > z_entrada and condicion_rango:
            entradas_corto.iloc[i] = True
            estado = -1
            barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto