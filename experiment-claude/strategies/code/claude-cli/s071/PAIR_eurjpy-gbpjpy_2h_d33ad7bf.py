import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 500, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "stop_z": (2.5, 6.0, "float"),
    "vol_pct": (50.0, 95.0, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, stop_z, vol_pct):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    spread_mean = spread.rolling(window=ventana, min_periods=ventana).mean()
    spread_std = spread.rolling(window=ventana, min_periods=ventana).std()
    z = (spread - spread_mean) / spread_std

    vol_n = 20
    ret_a = log_a.diff()
    ret_b = log_b.diff()
    vol_a = ret_a.rolling(window=vol_n, min_periods=vol_n).std()
    vol_b = ret_b.rolling(window=vol_n, min_periods=vol_n).std()
    joint_vol = np.sqrt(vol_a ** 2 + vol_b ** 2)

    vol_lookback = 500

    def _rango_percentil(valores):
        actual = valores[-1]
        return 100.0 * np.mean(valores <= actual)

    vol_percentil = joint_vol.rolling(
        window=vol_lookback, min_periods=vol_n
    ).apply(_rango_percentil, raw=True)

    shock = vol_percentil > vol_pct

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["spread_mean"] = spread_mean
    out["spread_std"] = spread_std
    out["z"] = z
    out["joint_vol"] = joint_vol
    out["vol_percentil"] = vol_percentil
    out["shock"] = shock
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, stop_z, vol_pct):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, stop_z, vol_pct)
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    HOLD_MAX_BARRAS = 36

    z_vals = ind["z"].values
    shock_vals = ind["shock"].values

    posicion = 0
    barras_en_pos = 0

    for i in range(len(idx)):
        zi = z_vals[i]
        shocki = shock_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if shocki and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif shocki and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = (
                abs(zi) < umbral_salida
                or abs(zi) > stop_z
                or barras_en_pos >= HOLD_MAX_BARRAS
            )
            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = entradas_largo.reindex(df_a.index, fill_value=False)
    salidas_largo = salidas_largo.reindex(df_a.index, fill_value=False)
    entradas_corto = entradas_corto.reindex(df_a.index, fill_value=False)
    salidas_corto = salidas_corto.reindex(df_a.index, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto