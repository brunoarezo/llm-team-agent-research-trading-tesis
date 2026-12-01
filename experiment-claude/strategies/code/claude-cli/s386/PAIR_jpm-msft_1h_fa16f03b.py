import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "disp_mult": (1.2, 4.0, "float"),
    "hold_max": (10, 150, "int"),
}


def _spread_stats(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    spread = np.log(close_a / close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    std = spread.rolling(window=ventana, min_periods=ventana).std()
    zscore = (spread - media) / std.replace(0.0, np.nan)

    disp_mediana = std.rolling(window=200, min_periods=200).median()

    return idx, spread, media, std, zscore, disp_mediana


def indicators(df_a, df_b, ventana, z_entry, z_exit, disp_mult, hold_max):
    idx, spread, media, std, zscore, disp_mediana = _spread_stats(df_a, df_b, ventana)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media_spread"] = media
    out["std_spread"] = std
    out["zscore"] = zscore
    out["disp_mediana"] = disp_mediana
    out["disp_ratio"] = std / disp_mediana.replace(0.0, np.nan)

    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, disp_mult, hold_max):
    idx, spread, media, std, zscore, disp_mediana = _spread_stats(df_a, df_b, ventana)

    n = len(idx)
    valido = zscore.notna() & disp_mediana.notna() & (std > 0.0)
    disp_ok = pd.Series(False, index=idx)
    disp_ok.loc[valido] = (std.loc[valido] <= disp_mult * disp_mediana.loc[valido])

    z_vals = zscore.to_numpy(copy=True)
    disp_ok_vals = disp_ok.to_numpy(copy=True)
    valido_vals = valido.to_numpy(copy=True)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        z_i = z_vals[i]
        tiene_dato = valido_vals[i] and not np.isnan(z_i)

        if posicion == 0:
            if tiene_dato and disp_ok_vals[i]:
                if z_i <= -z_entry:
                    entradas_largo[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif z_i >= z_entry:
                    entradas_corto[i] = True
                    posicion = -1
                    barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            cruzo_salida = tiene_dato and (z_i >= -z_exit)
            limite = barras_en_pos >= hold_max
            if cruzo_salida or limite:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            cruzo_salida = tiene_dato and (z_i <= z_exit)
            limite = barras_en_pos >= hold_max
            if cruzo_salida or limite:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo_s = pd.Series(entradas_largo, index=idx)
    salidas_largo_s = pd.Series(salidas_largo, index=idx)
    entradas_corto_s = pd.Series(entradas_corto, index=idx)
    salidas_corto_s = pd.Series(salidas_corto, index=idx)

    return entradas_largo_s, salidas_largo_s, entradas_corto_s, salidas_corto_s