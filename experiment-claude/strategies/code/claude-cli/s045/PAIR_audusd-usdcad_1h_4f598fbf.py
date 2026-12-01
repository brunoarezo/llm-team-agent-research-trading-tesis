import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.5, "float"),
    "hold_max": (10, 200, "int"),
    "vol_pct": (0.80, 0.98, "float"),
}


def indicators(df_a, df_b, z_win, z_in, z_out, hold_max, vol_pct):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Spread: log(audusd) + log(usdcad) -> equivale a audusd frente a un cad fuerte
    spread = log_a + log_b

    mean = spread.rolling(z_win, min_periods=z_win).mean()
    std = spread.rolling(z_win, min_periods=z_win).std()
    zscore = (spread - mean) / std

    # Volatilidad realizada del spread (retornos de la barra), sobre la misma ventana
    spread_ret = spread.diff()
    realized_vol = spread_ret.rolling(z_win, min_periods=z_win).std()

    # Rango móvil (percentil histórico expandido, sin usar datos futuros) de esa vol
    vol_rank = realized_vol.expanding(min_periods=z_win).rank(pct=True)

    out = pd.DataFrame(index=df_a.index)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["mean"] = mean
    out["std"] = std
    out["zscore"] = zscore
    out["realized_vol"] = realized_vol
    out["vol_rank"] = vol_rank
    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, hold_max, vol_pct):
    ind = indicators(df_a, df_b, z_win, z_in, z_out, hold_max, vol_pct)
    z = ind["zscore"]
    vol_rank = ind["vol_rank"]

    valid = z.notna() & vol_rank.notna()
    not_extreme_vol = vol_rank < vol_pct

    raw_long_entry = valid & not_extreme_vol & (z < -z_in)
    raw_short_entry = valid & not_extreme_vol & (z > z_in)
    exit_zone = valid & (z.abs() < z_out)

    n = len(df_a)
    entries_long = pd.Series(False, index=df_a.index)
    exits_long = pd.Series(False, index=df_a.index)
    entries_short = pd.Series(False, index=df_a.index)
    exits_short = pd.Series(False, index=df_a.index)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    z_vals = z.values
    raw_long_vals = raw_long_entry.values
    raw_short_vals = raw_short_entry.values
    exit_vals = exit_zone.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            continue

        if position == 0:
            if raw_long_vals[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
            elif raw_short_vals[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            force_exit = bars_in_trade >= hold_max
            if position == 1:
                if exit_vals[i] or force_exit:
                    exits_long.iloc[i] = True
                    position = 0
                    bars_in_trade = 0
            elif position == -1:
                if exit_vals[i] or force_exit:
                    exits_short.iloc[i] = True
                    position = 0
                    bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short