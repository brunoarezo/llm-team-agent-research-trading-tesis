import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),     # tamaño de la ventana para media/desv/rango del spread
    "z_in": (1.0, 3.0, "float"),     # umbral de z-score para entrar (dislocación extrema)
    "z_out": (0.0, 1.5, "float"),    # umbral de z-score para salir (reversión hacia el centro)
    "min_amp": (1.0, 6.0, "float"),  # amplitud mínima del residuo (en desviaciones típicas) para operar
    "hold_max": (5, 60, "int"),      # número máximo de barras en posición antes de forzar salida
}


def _spread_stats(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    std = spread.rolling(ventana, min_periods=ventana).std()
    amp = (
        spread.rolling(ventana, min_periods=ventana).max()
        - spread.rolling(ventana, min_periods=ventana).min()
    )

    std_safe = std.where(std > 1e-12)
    z = (spread - media) / std_safe
    amp_ratio = amp / std_safe

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "std": std,
            "z": z,
            "amp": amp,
            "amp_ratio": amp_ratio,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, ventana, umbral_z=None, z_in=None, z_out=None, min_amp=None, hold_max=None):
    # Firma flexible por compatibilidad, pero solo se usa 'ventana' aquí:
    # los valores continuos (spread, media, std, z, amp, amp_ratio) no
    # dependen de los umbrales de entrada/salida ni de hold_max.
    return _spread_stats(df_a, df_b, ventana)


def generate_signals(df_a, df_b, ventana, z_in, z_out, min_amp, hold_max):
    stats = _spread_stats(df_a, df_b, ventana)
    idx = stats.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0   # 0 = plano, 1 = largo el spread, -1 = corto el spread
    contador = 0

    z_vals = stats["z"]
    amp_vals = stats["amp_ratio"]

    for fecha in idx:
        zt = z_vals.loc[fecha]
        ampt = amp_vals.loc[fecha]

        if pd.isna(zt) or pd.isna(ampt):
            continue

        if posicion == 0:
            if zt < -z_in and ampt > min_amp:
                entradas_largo.loc[fecha] = True
                posicion = 1
                contador = 0
            elif zt > z_in and ampt > min_amp:
                entradas_corto.loc[fecha] = True
                posicion = -1
                contador = 0

        elif posicion == 1:
            contador += 1
            if zt >= -z_out or contador >= hold_max:
                salidas_largo.loc[fecha] = True
                posicion = 0
                contador = 0

        elif posicion == -1:
            contador += 1
            if zt <= z_out or contador >= hold_max:
                salidas_corto.loc[fecha] = True
                posicion = 0
                contador = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto