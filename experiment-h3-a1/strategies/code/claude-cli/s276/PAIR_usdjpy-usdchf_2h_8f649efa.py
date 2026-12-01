import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (10, 120, "int"),
    "vol_n": (10, 120, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, z_n, vol_n, z_entrada, z_salida, hold_max):
    # df_a = usdjpy, df_b = usdchf. El dolar comun se cancela en el cociente.
    idx = df_a.index
    close_a = df_a["close"]
    close_b = df_b.reindex(idx)["close"]

    r = close_a / close_b
    r = r / r.iloc[0]  # normalizado por su primer valor

    r_mean = r.rolling(z_n, min_periods=z_n).mean()
    r_std = r.rolling(z_n, min_periods=z_n).std()
    r_std_safe = r_std.replace(0.0, np.nan)

    z = (r - r_mean) / r_std_safe

    # mediana movil de la propia volatilidad del spread, para exigir
    # que el spread no este en compresion antes de operar
    std_median = r_std.rolling(vol_n, min_periods=vol_n).median()
    vol_ok = r_std > std_median

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["r_mean"] = r_mean
    out["r_std"] = r_std
    out["z"] = z
    out["std_median"] = std_median
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, z_n, vol_n, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, z_n, vol_n, z_entrada, z_salida, hold_max)
    idx = ind.index
    z = ind["z"]
    vol_ok = ind["vol_ok"]

    long_entry_cond = (z < -z_entrada) & vol_ok
    short_entry_cond = (z > z_entrada) & vol_ok

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    n = len(idx)
    position = 0   # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    for i in range(n):
        zi = z.iat[i]
        if pd.isna(zi):
            continue

        if position == 0:
            if bool(long_entry_cond.iat[i]):
                entradas_largo.iat[i] = True
                position = 1
                entry_bar = i
            elif bool(short_entry_cond.iat[i]):
                entradas_corto.iat[i] = True
                position = -1
                entry_bar = i

        elif position == 1:
            bars_held = i - entry_bar
            if abs(zi) < z_salida or bars_held >= hold_max:
                salidas_largo.iat[i] = True
                position = 0
                entry_bar = -1

        elif position == -1:
            bars_held = i - entry_bar
            if abs(zi) < z_salida or bars_held >= hold_max:
                salidas_corto.iat[i] = True
                position = 0
                entry_bar = -1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto