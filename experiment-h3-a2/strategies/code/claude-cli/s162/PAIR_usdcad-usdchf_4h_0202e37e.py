import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _calcular_z(df_a, df_b, ventana):
    """Spread log causal y su z-score sobre barras cerradas."""
    spread = np.log(df_a["close"]) - np.log(df_b["close"])
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    sigma = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / sigma
    z = z.replace([np.inf, -np.inf], np.nan)
    return spread, media, sigma, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    spread, media, sigma, z = _calcular_z(df_a, df_b, ventana)
    z_prev = z.shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    out["z_prev"] = z_prev
    out["umbral_entrada"] = umbral_entrada
    out["umbral_salida"] = umbral_salida
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max):
    spread, media, sigma, z = _calcular_z(df_a, df_b, ventana)
    z_prev = z.shift(1)

    z_f = z.fillna(0.0)
    z_prev_f = z_prev.fillna(0.0)
    valido = z.notna() & z_prev.notna()

    # Entrada largo del spread: cruce hacia abajo ya consumado bajo -umbral_entrada
    entradas_largo = valido & (z_f < -umbral_entrada) & (z_prev_f >= -umbral_entrada)

    # Entrada corto del spread: cruce hacia arriba ya consumado sobre +umbral_entrada
    entradas_corto = valido & (z_f > umbral_entrada) & (z_prev_f <= umbral_entrada)

    # Exclusividad estricta (por diseño ya no se solapan, se refuerza igualmente)
    entradas_corto = entradas_corto & (~entradas_largo)

    # Salida por reversión: |z| por debajo del umbral de salida
    salida_reversion = z.notna() & (z.abs() < umbral_salida)

    n = len(df_a.index)
    posiciones = np.arange(n)

    # --- salida por tiempo para la pata larga del spread ---
    idx_entrada_largo = np.where(entradas_largo.to_numpy(), posiciones, np.nan)
    idx_entrada_largo = pd.Series(idx_entrada_largo, index=df_a.index).ffill()
    barras_desde_largo = posiciones - idx_entrada_largo.to_numpy()
    salida_tiempo_largo = pd.Series(
        np.where(np.isnan(barras_desde_largo), False, barras_desde_largo >= hold_max),
        index=df_a.index,
    )

    # --- salida por tiempo para la pata corta del spread ---
    idx_entrada_corto = np.where(entradas_corto.to_numpy(), posiciones, np.nan)
    idx_entrada_corto = pd.Series(idx_entrada_corto, index=df_a.index).ffill()
    barras_desde_corto = posiciones - idx_entrada_corto.to_numpy()
    salida_tiempo_corto = pd.Series(
        np.where(np.isnan(barras_desde_corto), False, barras_desde_corto >= hold_max),
        index=df_a.index,
    )

    salidas_largo = salida_reversion | salida_tiempo_largo
    salidas_corto = salida_reversion | salida_tiempo_corto

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto