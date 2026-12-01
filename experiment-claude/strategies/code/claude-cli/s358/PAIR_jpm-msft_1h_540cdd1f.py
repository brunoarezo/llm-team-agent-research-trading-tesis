import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (5, 60, "int"),
    "n_z": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 80, "int"),
}


def _spread_z(df_a, df_b, n_lookback, n_z):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ret_a = np.log(close_a / close_a.shift(1))
    log_ret_b = np.log(close_b / close_b.shift(1))

    ret_acum_a = log_ret_a.rolling(window=n_lookback, min_periods=n_lookback).sum()
    ret_acum_b = log_ret_b.rolling(window=n_lookback, min_periods=n_lookback).sum()

    idx = df_a.index.intersection(df_b.index)
    ret_acum_a = ret_acum_a.reindex(idx)
    ret_acum_b = ret_acum_b.reindex(idx)

    spread = ret_acum_a - ret_acum_b

    media = spread.rolling(window=n_z, min_periods=n_z).mean()
    desv = spread.rolling(window=n_z, min_periods=n_z).std(ddof=0)

    z = (spread - media) / desv.replace(0.0, np.nan)

    valid = close_a.reindex(idx).notna() & close_b.reindex(idx).notna()

    out = pd.DataFrame(
        {
            "ret_acum_a": ret_acum_a,
            "ret_acum_b": ret_acum_b,
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "valid": valid,
        },
        index=idx,
    )
    return out


def indicators(df_a, df_b, n_lookback, n_z, umbral_z, umbral_salida, hold_max):
    out = _spread_z(df_a, df_b, n_lookback, n_z)
    out = out.drop(columns=["valid"])
    return out


def generate_signals(df_a, df_b, n_lookback, n_z, umbral_z, umbral_salida, hold_max):
    datos = _spread_z(df_a, df_b, n_lookback, n_z)
    z = datos["z"]
    valid = datos["valid"]

    idx = datos.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    valid_vals = valid.to_numpy()

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vi = valid_vals[i]

        if not vi or np.isnan(zi):
            if posicion != 0:
                barras_en_pos += 1
                if barras_en_pos >= hold_max:
                    if posicion == 1:
                        salidas_largo.iloc[i] = True
                    else:
                        salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_pos = 0
            continue

        if posicion == 0:
            if zi < -umbral_z:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > umbral_z:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_reversion = abs(zi) < umbral_salida
            salir_por_tiempo = barras_en_pos >= hold_max

            if salir_por_reversion or salir_por_tiempo:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto