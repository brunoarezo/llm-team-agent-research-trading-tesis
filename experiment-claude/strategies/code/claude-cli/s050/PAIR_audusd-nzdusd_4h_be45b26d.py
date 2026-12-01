import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_stop": (2.5, 6.0, "float"),
    "barras_max": (10, 120, "int"),
}


def _zscore(df_a, df_b, ventana):
    spread = np.log(df_a["close"]) - np.log(df_b["close"])
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desv.replace(0, np.nan)
    return spread, media, desv, z


def indicators(df_a, df_b, ventana, umbral_z, umbral_stop, barras_max):
    spread, media, desv, z = _zscore(df_a, df_b, ventana)
    z_prev = z.shift(1)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["zscore"] = z
    out["zscore_prev"] = z_prev
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_stop, barras_max):
    spread, media, desv, z = _zscore(df_a, df_b, ventana)
    z_prev = z.shift(1)

    valido = z.notna() & z_prev.notna()

    # Condiciones de entrada: spread barato/caro y dejando de ampliarse
    # (la desviación respecto a la barra anterior se reduce en magnitud,
    # es decir |z| actual <= |z| anterior, indicando inicio de reversión).
    dejando_de_ampliar_bajo = z >= z_prev  # z negativo, subiendo hacia 0 => reversión
    dejando_de_ampliar_alto = z <= z_prev  # z positivo, bajando hacia 0 => reversión

    entradas_largo = valido & (z < -umbral_z) & dejando_de_ampliar_bajo & (z.abs() < umbral_stop)
    entradas_corto = valido & (z > umbral_z) & dejando_de_ampliar_alto & (z.abs() < umbral_stop)

    # Evitar solape simultáneo (por construcción no puede darse, pero se
    # fuerza explícitamente la exclusión mutua).
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    # Cruce de cero: signo actual distinto del signo anterior, o toca cero.
    cruce_cero = valido & (((z <= 0) & (z_prev > 0)) | ((z >= 0) & (z_prev < 0)))

    # Ruptura: |z| supera el umbral de stop.
    ruptura = z.abs() > umbral_stop

    # Conteo de barras transcurridas desde una entrada, por marca temporal
    # de la última señal de entrada en cada dirección (sin usar futuro).
    idx = np.arange(len(df_a.index))

    def _bars_since_entry(entradas_bool):
        entradas_idx = np.where(entradas_bool.to_numpy(), idx, -1)
        # forward-fill del último índice de entrada visto hasta la barra actual
        ultimo_entry = pd.Series(entradas_idx, index=df_a.index).replace(-1, np.nan).ffill()
        barras_transcurridas = idx - ultimo_entry.to_numpy()
        return pd.Series(barras_transcurridas, index=df_a.index)

    barras_desde_largo = _bars_since_entry(entradas_largo)
    barras_desde_corto = _bars_since_entry(entradas_corto)

    tiempo_agotado_largo = barras_desde_largo >= barras_max
    tiempo_agotado_corto = barras_desde_corto >= barras_max

    salidas_largo = valido & (cruce_cero | ruptura | tiempo_agotado_largo)
    salidas_corto = valido & (cruce_cero | ruptura | tiempo_agotado_corto)

    entradas_largo = entradas_largo.fillna(False).astype(bool)
    entradas_corto = entradas_corto.fillna(False).astype(bool)
    salidas_largo = salidas_largo.fillna(False).astype(bool)
    salidas_corto = salidas_corto.fillna(False).astype(bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto