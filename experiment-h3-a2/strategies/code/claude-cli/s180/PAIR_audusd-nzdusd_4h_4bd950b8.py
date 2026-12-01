import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_n": (20, 200, "int"),        # ventana para media/desvio del log-spread
    "z_entry": (1.0, 3.0, "float"), # umbral de z-score para entrar
    "div_bars": (2, 12, "int"),     # ventana (barras 4h) para medir la divergencia de una jornada
    "div_ratio": (1.2, 4.0, "float"),  # cuanto debe dominar una pata sobre la otra
    "hold_max": (10, 60, "int"),    # barras maximas en la posicion
}


def indicators(df_a, df_b, z_n, z_entry, div_bars, div_ratio, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_spread = np.log(close_a) - np.log(close_b)
    mean = log_spread.rolling(window=z_n, min_periods=z_n).mean()
    std = log_spread.rolling(window=z_n, min_periods=z_n).std()
    zscore = (log_spread - mean) / std.replace(0.0, np.nan)

    ret_a = close_a.pct_change(periods=div_bars).abs()
    ret_b = close_b.pct_change(periods=div_bars).abs()

    eps = 1e-12
    ratio_ab = ret_a / (ret_b + eps)
    ratio_ba = ret_b / (ret_a + eps)
    asym_ratio = pd.concat([ratio_ab, ratio_ba], axis=1).max(axis=1)

    # z_entry, div_ratio y hold_max se usan en generate_signals (umbrales y
    # duracion maxima); aqui se aceptan para mantener firmas idénticas y se
    # exponen como referencia constante junto a los indicadores continuos.
    out = pd.DataFrame(
        {
            "log_spread": log_spread,
            "spread_mean": mean,
            "spread_std": std,
            "zscore": zscore,
            "ret_a_abs": ret_a,
            "ret_b_abs": ret_b,
            "asym_ratio": asym_ratio,
            "z_entry_thresh": pd.Series(z_entry, index=df_a.index),
            "div_ratio_thresh": pd.Series(div_ratio, index=df_a.index),
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, z_n, z_entry, div_bars, div_ratio, hold_max):
    ind = indicators(df_a, df_b, z_n, z_entry, div_bars, div_ratio, hold_max)
    zscore = ind["zscore"]
    asym_ratio = ind["asym_ratio"]

    raw_long_cond = (zscore < -z_entry) & (asym_ratio >= div_ratio)
    raw_short_cond = (zscore > z_entry) & (asym_ratio >= div_ratio)

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = zscore.to_numpy()
    long_cond_vals = raw_long_cond.to_numpy()
    short_cond_vals = raw_short_cond.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        z = z_vals[i]
        if np.isnan(z):
            continue

        if position == 0:
            if long_cond_vals[i]:
                position = 1
                bars_in_pos = 0
                entries_long.iloc[i] = True
            elif short_cond_vals[i]:
                position = -1
                bars_in_pos = 0
                entries_short.iloc[i] = True

        elif position == 1:
            bars_in_pos += 1
            if z >= 0.0 or bars_in_pos >= hold_max:
                exits_long.iloc[i] = True
                position = 0
                bars_in_pos = 0

        elif position == -1:
            bars_in_pos += 1
            if z <= 0.0 or bars_in_pos >= hold_max:
                exits_short.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entries_long, exits_long, entries_short, exits_short