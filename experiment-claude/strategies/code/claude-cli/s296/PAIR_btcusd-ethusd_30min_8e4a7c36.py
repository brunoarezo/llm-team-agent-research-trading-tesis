import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "vol_win": (10, 60, "int"),
    "hold_max": (10, 100, "int"),
}


def _spread_z(df_a, df_b, ventana):
    ret_a = np.log(df_a["close"]).diff()
    ret_b = np.log(df_b["close"]).diff()

    cum_ret_a = ret_a.rolling(ventana, min_periods=ventana).sum()
    cum_ret_b = ret_b.rolling(ventana, min_periods=ventana).sum()

    spread = cum_ret_a - cum_ret_b
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desvio = spread.rolling(ventana, min_periods=ventana).std()

    z = (spread - media) / desvio.replace(0.0, np.nan)
    return ret_a, spread, media, desvio, z


def indicators(df_a, df_b, ventana, z_entry, z_exit, vol_win, hold_max):
    ret_a, spread, media, desvio, z = _spread_z(df_a, df_b, ventana)

    vol_realizada = ret_a.rolling(vol_win, min_periods=vol_win).std()
    vol_mediana = vol_realizada.rolling(200, min_periods=200).median()
    regimen_activo = vol_realizada > vol_mediana

    out = pd.DataFrame(index=df_a.index)
    out["ret_a"] = ret_a
    out["spread"] = spread
    out["media_spread"] = media
    out["desvio_spread"] = desvio
    out["z"] = z
    out["vol_realizada"] = vol_realizada
    out["vol_mediana"] = vol_mediana
    out["regimen_activo"] = regimen_activo
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, vol_win, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, vol_win, hold_max)
    z = ind["z"]
    regimen_activo = ind["regimen_activo"].fillna(False)

    n = len(df_a)
    index = df_a.index

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    z_vals = z.to_numpy()
    regimen_vals = regimen_activo.to_numpy()
    z_valid = ~np.isnan(z_vals)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        if not z_valid[i]:
            barras_en_posicion = barras_en_posicion + 1 if posicion != 0 else 0
            continue

        zi = z_vals[i]

        if posicion == 0:
            if regimen_vals[i] and zi < -z_entry:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif regimen_vals[i] and zi > z_entry:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(zi) < z_exit or barras_en_posicion >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if abs(zi) < z_exit or barras_en_posicion >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=index)
    salidas_largo = pd.Series(salidas_largo, index=index)
    entradas_corto = pd.Series(entradas_corto, index=index)
    salidas_corto = pd.Series(salidas_corto, index=index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto