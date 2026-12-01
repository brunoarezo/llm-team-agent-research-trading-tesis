import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "z_len": (10, 80, "int"),
    "z_entrada": (1.0, 3.5, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (4, 60, "int"),
}


def _spread_zscore(df_a, df_b, lookback, z_len):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    common_index = close_a.index.intersection(close_b.index)
    common_index = common_index.sort_values()

    close_a = close_a.loc[common_index]
    close_b = close_b.loc[common_index]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    ret_acum_a = log_a - log_a.shift(lookback)
    ret_acum_b = log_b - log_b.shift(lookback)

    spread = ret_acum_a - ret_acum_b

    media = spread.rolling(window=z_len, min_periods=z_len).mean()
    desv = spread.rolling(window=z_len, min_periods=z_len).std(ddof=0)

    z = (spread - media) / desv
    z = z.replace([np.inf, -np.inf], np.nan)

    valid = close_a.notna() & close_b.notna()

    out = pd.DataFrame(
        {
            "ret_acum_a": ret_acum_a,
            "ret_acum_b": ret_acum_b,
            "spread": spread,
            "media_spread": media,
            "desv_spread": desv,
            "z": z,
            "valid": valid,
        },
        index=common_index,
    )
    return out


def indicators(df_a, df_b, lookback, z_len, z_entrada, z_salida, hold_max):
    out = _spread_zscore(df_a, df_b, lookback, z_len)
    return out.drop(columns=["valid"])


def generate_signals(df_a, df_b, lookback, z_len, z_entrada, z_salida, hold_max):
    calc = _spread_zscore(df_a, df_b, lookback, z_len)

    idx = calc.index
    z = calc["z"]
    valid = calc["valid"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy(copy=True)
    valid_vals = valid.to_numpy(copy=True)

    entradas_largo_vals = np.zeros(len(idx), dtype=bool)
    salidas_largo_vals = np.zeros(len(idx), dtype=bool)
    entradas_corto_vals = np.zeros(len(idx), dtype=bool)
    salidas_corto_vals = np.zeros(len(idx), dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(len(idx)):
        if not valid_vals[i] or np.isnan(z_vals[i]):
            if posicion != 0:
                barras_en_pos += 1
                if barras_en_pos >= hold_max:
                    if posicion == 1:
                        salidas_largo_vals[i] = True
                    else:
                        salidas_corto_vals[i] = True
                    posicion = 0
                    barras_en_pos = 0
            continue

        zi = z_vals[i]

        if posicion == 0:
            if zi < -z_entrada:
                entradas_largo_vals[i] = True
                posicion = 1
                barras_en_pos = 0
            elif zi > z_entrada:
                entradas_corto_vals[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir_por_reversion = abs(zi) < z_salida
            salir_por_tiempo = barras_en_pos >= hold_max

            if salir_por_reversion or salir_por_tiempo:
                if posicion == 1:
                    salidas_largo_vals[i] = True
                else:
                    salidas_corto_vals[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_vals, index=idx)
    salidas_largo = pd.Series(salidas_largo_vals, index=idx)
    entradas_corto = pd.Series(entradas_corto_vals, index=idx)
    salidas_corto = pd.Series(salidas_corto_vals, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto