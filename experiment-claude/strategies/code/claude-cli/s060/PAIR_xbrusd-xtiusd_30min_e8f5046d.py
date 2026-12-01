import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_n": (3, 20, "int"),
    "vol_n": (20, 100, "int"),
    "k": (1.0, 3.5, "float"),
    "act_pct": (0.3, 0.7, "float"),
    "max_hold": (4, 40, "int"),
}


def indicators(df_a, df_b, ret_n, vol_n, k, act_pct, max_hold):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    ret_a = a["close"].pct_change(ret_n)
    ret_b = b["close"].pct_change(ret_n)
    diff_ret = ret_a - ret_b

    vol_n_i = int(vol_n)
    diff_std = diff_ret.rolling(vol_n_i).std()
    zdiff = diff_ret / diff_std.replace(0, np.nan)

    # actividad relativa por tics: volumen de cada pata frente a su propia mediana móvil
    med_vol_a = a["volume"].rolling(vol_n_i).median()
    med_vol_b = b["volume"].rolling(vol_n_i).median()
    rel_vol_a = a["volume"] / med_vol_a.replace(0, np.nan)
    rel_vol_b = b["volume"] / med_vol_b.replace(0, np.nan)

    # baja actividad de la pata "rezagada": en spread barato la pata rezagada es A
    # (A cae de más / sube de menos, o A no acompaña movimiento de B), en spread caro es B.
    # Usamos: baja actividad en A cuando diff_ret < 0 (spread barato -> A rezagada)
    #         baja actividad en B cuando diff_ret > 0 (spread caro -> B rezagada)
    low_act_a = rel_vol_a < act_pct
    low_act_b = rel_vol_b < act_pct

    out = pd.DataFrame(index=idx)
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["diff_ret"] = diff_ret
    out["diff_std"] = diff_std
    out["zdiff"] = zdiff
    out["rel_vol_a"] = rel_vol_a
    out["rel_vol_b"] = rel_vol_b
    out["low_act_a"] = low_act_a
    out["low_act_b"] = low_act_b
    return out


def generate_signals(df_a, df_b, ret_n, vol_n, k, act_pct, max_hold):
    ind = indicators(df_a, df_b, ret_n, vol_n, k, act_pct, max_hold)
    idx = ind.index

    zdiff = ind["zdiff"]
    low_act_a = ind["low_act_a"].fillna(False)
    low_act_b = ind["low_act_b"].fillna(False)

    cheap = (zdiff < -k) & low_act_a
    expensive = (zdiff > k) & low_act_b

    cheap = cheap.fillna(False)
    expensive = expensive.fillna(False)

    entries_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    diff_ret = ind["diff_ret"]

    position = 0  # 1 = largo spread, -1 = corto spread
    entry_i = -1
    cum_diff = 0.0
    max_hold_i = int(max_hold)

    diff_vals = diff_ret.values
    cheap_vals = cheap.values
    expensive_vals = expensive.values

    for i in range(len(idx)):
        d = diff_vals[i]
        d_valid = not np.isnan(d)

        if position == 0:
            if cheap_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                entry_i = i
                cum_diff = 0.0
            elif expensive_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                entry_i = i
                cum_diff = 0.0
        elif position == 1:
            if d_valid:
                cum_diff += d
            bars_held = i - entry_i
            if (d_valid and cum_diff >= 0) or bars_held >= max_hold_i:
                exits_long.iloc[i] = True
                position = 0
                entry_i = -1
                cum_diff = 0.0
        elif position == -1:
            if d_valid:
                cum_diff += d
            bars_held = i - entry_i
            if (d_valid and cum_diff <= 0) or bars_held >= max_hold_i:
                exits_short.iloc[i] = True
                position = 0
                entry_i = -1
                cum_diff = 0.0

    return entries_long, exits_long, entries_short, exits_short