import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "vol_min": (0.0005, 0.01, "float"),
    "hold_max": (5, 100, "int"),
}


def _spread(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    return log_a - (-1.0) * log_b


def indicators(df_a, df_b, ventana, z_in, z_out, vol_min, hold_max):
    spread = _spread(df_a, df_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desv.replace(0.0, np.nan)

    out = pd.DataFrame(index=spread.index)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_ok"] = desv >= vol_min
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, vol_min, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, vol_min, hold_max)
    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)

    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_ok_vals = vol_ok.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]
        valid = not np.isnan(zi)

        if position == 0:
            if valid and vol_ok_vals[i]:
                if zi <= -z_in:
                    entradas_largo.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi >= z_in:
                    entradas_corto.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_by_time = bars_in_pos >= hold_max

            if position == 1:
                exit_by_z = valid and (zi >= -z_out)
                if exit_by_z or exit_by_time:
                    salidas_largo.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
            elif position == -1:
                exit_by_z = valid and (zi <= z_out)
                if exit_by_z or exit_by_time:
                    salidas_corto.iloc[i] = True
                    position = 0
                    bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto