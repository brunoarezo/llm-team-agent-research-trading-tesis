import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "act_mult": (1.2, 4.0, "float"),
    "exit_frac": (0.2, 0.8, "float"),
    "hold_max": (5, 60, "int"),
}

_ACT_WIN = 200  # ventana fija de normalizacion de actividad (mediana), no es libre


def _common(df_a, df_b):
    idx = df_a.index.intersection(df_b.index)
    return df_a.loc[idx], df_b.loc[idx]


def indicators(df_a, df_b, ventana, umbral_z, act_mult, exit_frac, hold_max):
    a, b = _common(df_a, df_b)

    ret_a = np.log(a["close"]).diff()
    ret_b = np.log(b["close"]).diff()
    d = ret_a - ret_b

    d_std = d.rolling(ventana, min_periods=ventana).std()

    act_raw = a["volume"] / b["volume"].replace(0, np.nan)
    act_median = act_raw.rolling(_ACT_WIN, min_periods=max(20, _ACT_WIN // 4)).median()
    act_norm = act_raw / act_median

    spread = np.log(a["close"]) - np.log(b["close"])

    umbral = umbral_z * d_std

    out = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "d": d,
            "d_std": d_std,
            "umbral": umbral,
            "act_raw": act_raw,
            "act_norm": act_norm,
            "spread": spread,
        },
        index=a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, act_mult, exit_frac, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, act_mult, exit_frac, hold_max)

    idx = ind.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    d = ind["d"].values
    umbral = ind["umbral"].values
    act_norm = ind["act_norm"].values
    spread = ind["spread"].values

    inv_act_mult = 1.0 / act_mult

    position = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0
    spread_entry = np.nan
    d_entry_abs = np.nan

    for i in range(n):
        di = d[i]
        ui = umbral[i]
        acti = act_norm[i]
        spi = spread[i]

        valid = not (math.isnan(di) or math.isnan(ui) or math.isnan(acti) or math.isnan(spi))

        if position == 0:
            if valid:
                cond_long = (di < -ui) and (acti > act_mult)
                cond_short = (di > ui) and (acti < inv_act_mult)

                if cond_long and not cond_short:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                    spread_entry = spi
                    d_entry_abs = abs(di)
                elif cond_short and not cond_long:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
                    spread_entry = spi
                    d_entry_abs = abs(di)
        else:
            bars_in_pos += 1
            timeout = bars_in_pos >= hold_max

            if position == 1:
                recovered = (spi - spread_entry) if not math.isnan(spi) else -np.inf
                target = exit_frac * d_entry_abs
                if timeout or (not math.isnan(recovered) and recovered >= target):
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
                    spread_entry = np.nan
                    d_entry_abs = np.nan
            elif position == -1:
                recovered = (spread_entry - spi) if not math.isnan(spi) else -np.inf
                target = exit_frac * d_entry_abs
                if timeout or (not math.isnan(recovered) and recovered >= target):
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_pos = 0
                    spread_entry = np.nan
                    d_entry_abs = np.nan

    return entries_long, exits_long, entries_short, exits_short