import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_stop": (2.5, 5.0, "float"),
    "rev_frac": (0.3, 0.9, "float"),
    "hold_max": (3, 30, "int"),
}


def _log_returns(df):
    close = df["close"]
    return np.log(close / close.shift(1))


def indicators(df_a, df_b, vol_n, z_in, z_stop, rev_frac, hold_max):
    idx = df_a.index.intersection(df_b.index)
    r_e = _log_returns(df_a.loc[idx])
    r_g = _log_returns(df_b.loc[idx])

    d = r_e - r_g
    sd = d.rolling(vol_n).std()
    z = d / sd

    same_dir = (r_e * r_g) > 0

    out = pd.DataFrame(index=idx)
    out["r_e"] = r_e
    out["r_g"] = r_g
    out["d"] = d
    out["sd"] = sd
    out["z"] = z
    out["same_dir"] = same_dir
    return out


def generate_signals(df_a, df_b, vol_n, z_in, z_stop, rev_frac, hold_max):
    ind = indicators(df_a, df_b, vol_n, z_in, z_stop, rev_frac, hold_max)
    idx = ind.index
    n = len(idx)

    d = ind["d"].values
    sd = ind["sd"].values
    same_dir = ind["same_dir"].values

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    valid = ~np.isnan(d) & ~np.isnan(sd) & (sd > 0)

    raw_long_entry = valid & same_dir & (d < -z_in * sd)
    raw_short_entry = valid & same_dir & (d > z_in * sd)

    # Estado de posición simulada para determinar salidas coherentes con la entrada
    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_d_cum = 0.0  # dislocación inicial acumulada al entrar (con signo)
    cum_since_entry = 0.0  # retorno relativo acumulado desde la entrada
    bars_in_pos = 0

    for i in range(n):
        if not valid[i]:
            if position != 0:
                bars_in_pos += 1
            continue

        di = d[i]
        sdi = sd[i]

        if position == 0:
            if raw_long_entry[i]:
                entradas_largo[i] = True
                position = 1
                entry_d_cum = di
                cum_since_entry = di
                bars_in_pos = 0
            elif raw_short_entry[i]:
                entradas_corto[i] = True
                position = -1
                entry_d_cum = di
                cum_since_entry = di
                bars_in_pos = 0
        else:
            # actualizar acumulados de la posición abierta
            cum_since_entry += di
            bars_in_pos += 1

            if position == 1:
                # entramos porque d era muy negativo; reversión = cum_since_entry sube hacia 0
                reverted = cum_since_entry - entry_d_cum
                target = -entry_d_cum * rev_frac
                hit_revert = reverted >= target if entry_d_cum < 0 else False
                hit_stop = cum_since_entry < -z_stop * sdi
                hit_time = bars_in_pos >= hold_max
                if hit_revert or hit_stop or hit_time:
                    salidas_largo[i] = True
                    position = 0
                    entry_d_cum = 0.0
                    cum_since_entry = 0.0
                    bars_in_pos = 0
            elif position == -1:
                reverted = entry_d_cum - cum_since_entry
                target = entry_d_cum * rev_frac
                hit_revert = reverted >= target if entry_d_cum > 0 else False
                hit_stop = cum_since_entry > z_stop * sdi
                hit_time = bars_in_pos >= hold_max
                if hit_revert or hit_stop or hit_time:
                    salidas_corto[i] = True
                    position = 0
                    entry_d_cum = 0.0
                    cum_since_entry = 0.0
                    bars_in_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto