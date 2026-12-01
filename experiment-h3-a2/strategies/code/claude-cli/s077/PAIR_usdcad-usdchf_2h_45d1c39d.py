import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (20, 200, "int"),
    "n_z": (10, 100, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.05, 0.8, "float"),
    "hold_max": (5, 80, "int"),
}


def _spread_zscore(df_a, df_b, n_media, n_z):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    ma_a = log_a.rolling(window=n_media, min_periods=n_media).mean()
    ma_b = log_b.rolling(window=n_media, min_periods=n_media).mean()

    norm_a = log_a - ma_a
    norm_b = log_b - ma_b

    std_a = norm_a.rolling(window=n_media, min_periods=n_media).std()
    std_b = norm_b.rolling(window=n_media, min_periods=n_media).std()

    z_a = norm_a / std_a.replace(0, np.nan)
    z_b = norm_b / std_b.replace(0, np.nan)

    spread = z_a - z_b

    spread_media = spread.rolling(window=n_z, min_periods=n_z).mean()
    spread_std = spread.rolling(window=n_z, min_periods=n_z).std()

    z_spread = (spread - spread_media) / spread_std.replace(0, np.nan)

    amplitud_mediana = spread_std.rolling(window=n_media, min_periods=n_media).median()

    return spread, z_spread, spread_std, amplitud_mediana


def indicators(df_a, df_b, n_media, n_z, umbral_z, z_salida, hold_max):
    spread, z_spread, spread_std, amplitud_mediana = _spread_zscore(
        df_a, df_b, n_media, n_z
    )

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["z_spread"] = z_spread
    out["spread_std"] = spread_std
    out["amplitud_mediana"] = amplitud_mediana
    out["filtro_amplitud"] = spread_std > amplitud_mediana
    return out


def generate_signals(df_a, df_b, n_media, n_z, umbral_z, z_salida, hold_max):
    ind = indicators(df_a, df_b, n_media, n_z, umbral_z, z_salida, hold_max)
    z = ind["z_spread"]
    filtro = ind["filtro_amplitud"]

    n = len(df_a.index)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    filtro_vals = filtro.values
    valid = ~np.isnan(z_vals)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]
        fi = bool(filtro_vals[i]) if not pd.isna(filtro_vals[i]) else False

        cierre_por_cruce = abs(zi) <= z_salida
        cierre_por_tiempo = barras_en_pos >= hold_max if (en_largo or en_corto) else False

        # Señales de giro directo (spread caro <-> spread barato) que exigen
        # cerrar la posición contraria en la MISMA barra, antes/junto con abrir.
        senal_entrada_larga = fi and (zi < -umbral_z)
        senal_entrada_corta = fi and (zi > umbral_z)

        if en_largo:
            # Salir por cruce de cero, por tiempo, o porque el spread ha girado
            # directamente hacia el lado caro (lo que exigiría abrir corto).
            if cierre_por_cruce or cierre_por_tiempo or senal_entrada_corta:
                salidas_largo.iloc[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            if cierre_por_cruce or cierre_por_tiempo or senal_entrada_larga:
                salidas_corto.iloc[i] = True
                en_corto = False
                barras_en_pos = 0

        # Tras procesar la salida, se puede abrir en la misma barra si toca.
        if not en_largo and not en_corto:
            if senal_entrada_larga:
                entradas_largo.iloc[i] = True
                en_largo = True
                barras_en_pos = 0
            elif senal_entrada_corta:
                entradas_corto.iloc[i] = True
                en_corto = True
                barras_en_pos = 0
        else:
            barras_en_pos += 1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto