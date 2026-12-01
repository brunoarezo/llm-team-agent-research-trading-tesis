import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.5, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "vol_min": (0.3, 1.2, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, z_entry, z_exit, vol_min, hold_max):
    common_idx = df_a.index.intersection(df_b.index)

    close_a = df_a.loc[common_idx, "close"].astype(float).copy()
    close_b = df_b.loc[common_idx, "close"].astype(float).copy()

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = (log_a - log_b).rename("spread")
    media = spread.rolling(window=ventana, min_periods=ventana).mean().rename("media")
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0).rename("desviacion")

    z = ((spread - media) / desviacion).rename("z")
    z = z.replace([np.inf, -np.inf], np.nan)

    vol_hist_mediana = desviacion.expanding(min_periods=ventana).median().rename("vol_hist_mediana")
    vol_ok = (desviacion >= (vol_min * vol_hist_mediana)).rename("vol_ok")
    vol_ok = vol_ok.where(desviacion.notna() & vol_hist_mediana.notna(), other=False)

    out = pd.concat([spread, media, desviacion, z, vol_hist_mediana, vol_ok], axis=1)
    out.index = common_idx
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, vol_min, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, vol_min, hold_max)

    idx = ind.index
    z_vals = ind["z"].tolist()
    vol_ok_vals = ind["vol_ok"].tolist()
    n = len(idx)

    long_entries = [False] * n
    long_exits = [False] * n
    short_entries = [False] * n
    short_exits = [False] * n

    position = 0
    bars_in_pos = 0

    for i in range(n):
        z_i = z_vals[i]
        valid_i = bool(vol_ok_vals[i]) if vol_ok_vals[i] is not None else False
        z_is_nan = z_i is None or (isinstance(z_i, float) and np.isnan(z_i))

        if position == 0:
            if not z_is_nan and valid_i:
                if z_i < -z_entry:
                    long_entries[i] = True
                    position = 1
                    bars_in_pos = 0
                elif z_i > z_entry:
                    short_entries[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_now = False

            if not z_is_nan and abs(z_i) < z_exit:
                exit_now = True
            if bars_in_pos >= hold_max:
                exit_now = True

            if exit_now:
                if position == 1:
                    long_exits[i] = True
                else:
                    short_exits[i] = True
                position = 0
                bars_in_pos = 0

    entradas_largo = pd.Series(long_entries, index=idx, dtype=bool)
    salidas_largo = pd.Series(long_exits, index=idx, dtype=bool)
    entradas_corto = pd.Series(short_entries, index=idx, dtype=bool)
    salidas_corto = pd.Series(short_exits, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto