import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reversión del spread eurusd-gbpusd por dislocación del residuo dólar-neutral
# ---------------------------------------------------------------------------
# Se opera el spread log(eurusd) - log(gbpusd). Ambas divisas comparten el
# mismo factor dólar dominante, así que ese factor se cancela y queda el
# residuo eurgbp. Cuando el residuo se aleja demasiado de su media móvil
# (z-score alto) se asume flujo de cobertura concentrado en una sola pata y
# se apuesta a la reversión, siempre que la volatilidad reciente del spread
# no esté en un percentil extremo (evita entrar en rupturas de régimen).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (20, 200, "int"),        # ventana de la media/desviación del spread
    "z_entrada": (1.0, 3.0, "float"),   # umbral de |z| para abrir posición
    "z_salida": (0.1, 1.0, "float"),    # umbral de |z| para cerrar por reversión
    "percentil_vol": (0.3, 0.9, "float"),  # percentil máximo de vol reciente permitido para entrar
    "hold_max": (10, 200, "int"),       # barras máximas con la posición abierta
}

_VENTANA_PCT_VOL = 500  # ventana fija (no libre) para el percentil de volatilidad


def _percentil_causal(arr):
    # Fracción de observaciones de la ventana (incluida la actual) que están
    # por debajo o igual al último valor. Solo usa datos dentro de la
    # ventana rolling (causal, sin mirar al futuro).
    ultimo = arr[-1]
    if np.isnan(ultimo):
        return np.nan
    validos = arr[~np.isnan(arr)]
    if validos.size == 0:
        return np.nan
    return float((validos <= ultimo).mean())


def indicators(df_a, df_b, ventana, z_entrada, z_salida, percentil_vol, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()

    zscore = (spread - media) / desv
    zscore = zscore.replace([np.inf, -np.inf], np.nan)

    min_periods_vol = min(_VENTANA_PCT_VOL, max(ventana, 10))
    vol_percentil = desv.rolling(
        _VENTANA_PCT_VOL, min_periods=min_periods_vol
    ).apply(_percentil_causal, raw=True)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media_spread": media,
            "desv_spread": desv,
            "zscore": zscore,
            "vol_percentil": vol_percentil,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, percentil_vol, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, percentil_vol, hold_max)
    idx = ind.index

    # Solo se usan datos cerrados hasta la barra anterior: se desplaza una
    # barra el z-score y el filtro de volatilidad antes de decidir la señal
    # de la barra actual.
    z_prev = ind["zscore"].shift(1)
    vol_pct_prev = ind["vol_percentil"].shift(1)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z_prev.to_numpy()
    vol_vals = vol_pct_prev.to_numpy()

    for i in range(len(idx)):
        z = z_vals[i]
        vf = vol_vals[i]

        if np.isnan(z):
            continue

        filtro_vol_ok = (not np.isnan(vf)) and (vf < percentil_vol)

        if posicion == 0:
            if filtro_vol_ok and z < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif filtro_vol_ok and z > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            reversion = abs(z) < z_salida
            tiempo_agotado = barras_en_posicion >= hold_max

            if posicion == 1 and (reversion or tiempo_agotado):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
            elif posicion == -1 and (reversion or tiempo_agotado):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto