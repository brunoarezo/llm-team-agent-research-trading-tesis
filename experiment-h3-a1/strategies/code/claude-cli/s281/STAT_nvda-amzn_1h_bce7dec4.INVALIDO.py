import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_corta": (5, 40, "int"),
    "ventana_vol": (10, 80, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "hold_max": (2, 15, "int"),
}


def _align(df_a, df_b):
    idx = df_a.index.intersection(df_b.index).sort_values()
    a = df_a.loc[idx]
    b = df_b.loc[idx]
    return a, b, idx


def _session_info(idx):
    dates = pd.Series(idx.date, index=idx)
    pos_in_session = dates.groupby(dates).cumcount()
    size_in_session = dates.groupby(dates).transform("size")
    is_first_bar = pos_in_session == 0
    bars_remaining = size_in_session - pos_in_session - 1
    is_last_bar = bars_remaining == 0
    return is_first_bar, is_last_bar, bars_remaining


def indicators(df_a, df_b, ventana_corta, ventana_vol, umbral_entrada, umbral_salida, hold_max):
    a, b, idx = _align(df_a, df_b)

    spread = np.log(a["close"]) - np.log(b["close"])
    sma = spread.rolling(window=ventana_corta, min_periods=ventana_corta).mean()
    d = spread - sma

    diffs = spread.diff()
    sigma = diffs.rolling(window=ventana_vol, min_periods=ventana_vol).std(ddof=1) * np.sqrt(ventana_corta)
    sigma_safe = sigma.replace(0.0, np.nan)
    z = d / sigma_safe

    is_first_bar, is_last_bar, bars_remaining = _session_info(idx)

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["sma"] = sma
    out["d"] = d
    out["sigma"] = sigma
    out["z"] = z
    out["is_first_bar"] = is_first_bar
    out["is_last_bar"] = is_last_bar
    out["bars_remaining"] = bars_remaining
    return out


def generate_signals(df_a, df_b, ventana_corta, ventana_vol, umbral_entrada, umbral_salida, hold_max):
    ind = indicators(df_a, df_b, ventana_corta, ventana_vol, umbral_entrada, umbral_salida, hold_max)
    n = len(ind)

    long_entry = pd.Series(False, index=ind.index)
    long_exit = pd.Series(False, index=ind.index)
    short_entry = pd.Series(False, index=ind.index)
    short_exit = pd.Series(False, index=ind.index)

    z = ind["z"].values
    is_first_bar = ind["is_first_bar"].values
    is_last_bar = ind["is_last_bar"].values
    bars_remaining = ind["bars_remaining"].values

    state = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_i = -1

    for i in range(n):
        zi = z[i]
        z_valid = not np.isnan(zi)

        if state == 0:
            if z_valid:
                puede_entrar = (not is_first_bar[i]) and (bars_remaining[i] >= 2)
                if puede_entrar and zi <= -umbral_entrada:
                    long_entry.iloc[i] = True
                    state = 1
                    entry_i = i
                elif puede_entrar and zi >= umbral_entrada:
                    short_entry.iloc[i] = True
                    state = -1
                    entry_i = i
        else:
            bars_held = i - entry_i
            dislocacion_absorbida = z_valid and (abs(zi) <= umbral_salida)
            cierre_forzoso = bars_held >= hold_max or is_last_bar[i]
            if dislocacion_absorbida or cierre_forzoso:
                if state == 1:
                    long_exit.iloc[i] = True
                else:
                    short_exit.iloc[i] = True
                state = 0
                entry_i = -1

    return long_entry, long_exit, short_entry, short_exit