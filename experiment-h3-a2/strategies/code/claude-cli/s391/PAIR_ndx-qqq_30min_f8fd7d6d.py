import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 300, "int"),
    "entrada_z": (1.0, 4.0, "float"),
    "salida_z": (0.1, 1.2, "float"),
    "corr_min": (0.5, 0.95, "float"),
    "hold_max": (4, 60, "int"),
}


def _calc(df_a, df_b, ventana, corr_min):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_ratio = np.log(close_a) - np.log(close_b)
    media = log_ratio.rolling(ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(ventana, min_periods=ventana).std()
    z = (log_ratio - media) / desv

    ret_a = np.log(close_a).diff()
    ret_b = np.log(close_b).diff()
    corr = ret_a.rolling(ventana, min_periods=ventana).corr(ret_b)

    corr_ok = corr > corr_min

    out = pd.DataFrame(index=close_a.index)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["corr"] = corr
    out["corr_ok"] = corr_ok
    return out


def indicators(df_a, df_b, ventana, entrada_z, salida_z, corr_min, hold_max):
    out = _calc(df_a, df_b, ventana, corr_min)
    return out


def generate_signals(df_a, df_b, ventana, entrada_z, salida_z, corr_min, hold_max):
    calc = _calc(df_a, df_b, ventana, corr_min)
    z = calc["z"]
    corr_ok = calc["corr_ok"].fillna(False)

    idx = z.index
    n = len(idx)

    valid = z.notna() & corr_ok

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.values
    valid_vals = valid.values

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        ok = valid_vals[i]

        if position == 0:
            if ok and zi < -entrada_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif ok and zi > entrada_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            corr_break = not ok
            if position == 1:
                exit_reversion = (not np.isnan(zi)) and (zi > -salida_z)
                exit_hold = bars_in_pos >= hold_max
                if corr_break or exit_reversion or exit_hold:
                    salidas_largo.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                exit_reversion = (not np.isnan(zi)) and (zi < salida_z)
                exit_hold = bars_in_pos >= hold_max
                if corr_break or exit_reversion or exit_hold:
                    salidas_corto.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto