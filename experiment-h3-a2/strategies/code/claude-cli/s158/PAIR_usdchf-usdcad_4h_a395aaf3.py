import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Estrategia: reversión del spread usdchf-usdcad por z-score del residuo log
# en 4h, con filtro de régimen de volatilidad y stop temporal.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "ventana": (20, 200, "int"),        # lookback para media/desv del spread log
    "z_entrada": (1.0, 3.0, "float"),   # umbral de z-score para abrir
    "z_salida": (0.0, 1.5, "float"),    # umbral de z-score para cerrar (cerca de 0)
    "hold_max": (5, 60, "int"),         # barras máximas en posición sin reversión
    "vol_ratio_max": (1.5, 5.0, "float"),  # filtro de régimen: vol corta vs mediana
}


def _compute_core(df_a, df_b, ventana, vol_ratio_max):
    """Calcula el residuo log, su z-score y el filtro de régimen de volatilidad.
    Todo el cómputo es causal (rolling con datos hasta la barra actual)."""
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    spread = np.log(close_a) - np.log(close_b)

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()
    desv_segura = desv.replace(0.0, np.nan)
    z = (spread - media) / desv_segura

    # Filtro de régimen: volatilidad de corto plazo del residuo comparada
    # con su mediana histórica dentro de la misma ventana larga (causal).
    ventana_corta = max(5, ventana // 5)
    vol_corta = spread.diff().rolling(window=ventana_corta, min_periods=ventana_corta).std()
    vol_mediana = vol_corta.rolling(window=ventana, min_periods=ventana).median()
    vol_mediana_segura = vol_mediana.replace(0.0, np.nan)
    vol_ratio = vol_corta / vol_mediana_segura

    regime_ok = vol_ratio <= vol_ratio_max

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desv,
            "z": z,
            "vol_corta": vol_corta,
            "vol_mediana": vol_mediana,
            "vol_ratio": vol_ratio,
            "regime_ok": regime_ok,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_ratio_max):
    core = _compute_core(df_a, df_b, ventana, vol_ratio_max)
    core["z_entrada_umbral"] = z_entrada
    core["z_salida_umbral"] = z_salida
    core["hold_max"] = hold_max
    return core


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_ratio_max):
    core = _compute_core(df_a, df_b, ventana, vol_ratio_max)
    idx = core.index
    n = len(idx)

    z_vals = core["z"].to_numpy()
    regime_vals = core["regime_ok"].to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        reg = regime_vals[i]

        if np.isnan(zi) or not isinstance(reg, (bool, np.bool_)):
            continue
        if np.isnan(zi):
            continue

        if position == 0:
            if reg and zi < -z_entrada:
                entradas_largo[i] = True
                position = 1
                bars_held = 0
            elif reg and zi > z_entrada:
                entradas_corto[i] = True
                position = -1
                bars_held = 0

        elif position == 1:
            bars_held += 1
            if zi > -z_salida or bars_held >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_held = 0

        elif position == -1:
            bars_held += 1
            if zi < z_salida or bars_held >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_held = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto