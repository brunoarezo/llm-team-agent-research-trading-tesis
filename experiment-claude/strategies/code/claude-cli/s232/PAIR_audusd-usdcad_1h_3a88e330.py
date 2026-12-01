import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
}


def _z_components(df_a, df_b, z_win):
    aud = df_a["close"]
    cad_larga = 1.0 / df_b["close"]

    aud_ma = aud.rolling(z_win).mean()
    cad_ma = cad_larga.rolling(z_win).mean()

    logspread = np.log(aud / aud_ma) - np.log(cad_larga / cad_ma)

    spread_mean = logspread.rolling(z_win).mean()
    spread_std = logspread.rolling(z_win).std()

    z = (logspread - spread_mean) / spread_std.replace(0.0, np.nan)

    return aud, cad_larga, logspread, spread_mean, spread_std, z


def indicators(df_a, df_b, z_win, z_entrada, z_salida, hold_max):
    aud, cad_larga, logspread, spread_mean, spread_std, z = _z_components(
        df_a, df_b, z_win
    )

    out = pd.DataFrame(index=df_a.index)
    out["aud"] = aud
    out["cad_larga"] = cad_larga
    out["logspread"] = logspread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    return out


def generate_signals(df_a, df_b, z_win, z_entrada, z_salida, hold_max):
    _, _, _, _, _, z = _z_components(df_a, df_b, z_win)

    n = len(z)
    idx = z.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if zi < -z_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_reversion = abs(zi) < z_salida
            salir_por_tiempo = barras_en_pos >= hold_max

            if posicion == 1 and (salir_por_reversion or salir_por_tiempo):
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
            elif posicion == -1 and (salir_por_reversion or salir_por_tiempo):
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto