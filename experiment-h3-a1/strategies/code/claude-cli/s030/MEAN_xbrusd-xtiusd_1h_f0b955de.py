import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_z": (20, 100, "int"),
    "umbral_entrada": (0.5, 2.5, "float"),
    "umbral_salida": (0.05, 0.35, "float"),
    "vol_mult": (0.8, 1.6, "float"),
    "vol_window": (10, 30, "int"),
}


def indicators(df_a, df_b, ventana_z, umbral_entrada, umbral_salida, vol_mult, vol_window):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    spread_mean = spread.rolling(ventana_z, min_periods=ventana_z).mean()
    spread_std = spread.rolling(ventana_z, min_periods=ventana_z).std()
    zscore = (spread - spread_mean) / spread_std

    vol_b = df_b["volume"]
    hour_of_day = df_b.index.hour
    hour_key = pd.Series(hour_of_day, index=df_b.index)

    min_p = max(3, vol_window // 2)
    # Media histórica de volumen para la misma hora del día, usando solo
    # observaciones de días anteriores (shift(1) antes de la ventana móvil).
    vol_avg_same_hour = vol_b.groupby(hour_key).transform(
        lambda s: s.shift(1).rolling(vol_window, min_periods=min_p).mean()
    )
    vol_ratio = vol_b / vol_avg_same_hour

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["zscore"] = zscore
    out["vol_avg_same_hour"] = vol_avg_same_hour
    out["vol_ratio"] = vol_ratio
    out["hour"] = hour_of_day
    return out


def generate_signals(df_a, df_b, ventana_z, umbral_entrada, umbral_salida, vol_mult, vol_window):
    ind = indicators(df_a, df_b, ventana_z, umbral_entrada, umbral_salida, vol_mult, vol_window)

    z = ind["zscore"]
    hour = ind["hour"]
    vol_ratio = ind["vol_ratio"]

    # Barra que cubre el cierre del pit americano (19:00-20:00 UTC) y barra
    # de apertura plena europea del día siguiente (12:00 UTC).
    is_close_pit_bar = hour == 19
    is_europe_bar = hour == 12

    vol_cond = vol_ratio > vol_mult

    entries_largo = is_close_pit_bar & (z < -umbral_entrada) & vol_cond
    entries_corto = is_close_pit_bar & (z > umbral_entrada) & vol_cond

    # El lado del spread (por encima o por debajo de su media) se usa como
    # proxy causal de qué posición podría estar abierta, evitando que las
    # cuatro señales se solapen entre sí en la misma barra.
    lado_negativo = z < 0
    lado_positivo = z >= 0

    salidas_largo = lado_negativo & ((z > -umbral_salida) | is_europe_bar)
    salidas_corto = lado_positivo & ((z < umbral_salida) | is_europe_bar)

    entries_largo = entries_largo.fillna(False)
    entries_corto = entries_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entries_largo, salidas_largo, entries_corto, salidas_corto