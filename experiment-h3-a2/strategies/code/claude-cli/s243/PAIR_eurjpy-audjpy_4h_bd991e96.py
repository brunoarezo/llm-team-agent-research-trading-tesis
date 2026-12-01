import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (5, 40, "int"),
    "lookback": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, n, lookback, z_entry, z_exit, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    r_eur = log_a - log_a.shift(n)
    r_aud = log_b - log_b.shift(n)

    d = r_eur - r_aud
    d_std = d.rolling(lookback).std()

    zd = d / d_std

    same_sign = np.sign(r_eur) == np.sign(r_aud)
    valid = same_sign & r_eur.notna() & r_aud.notna() & (r_eur != 0) & (r_aud != 0)

    out = pd.DataFrame(index=df_a.index)
    out["r_eur"] = r_eur
    out["r_aud"] = r_aud
    out["d"] = d
    out["d_std"] = d_std
    out["zd"] = zd
    out["same_sign"] = same_sign
    out["valid"] = valid

    return out


def generate_signals(df_a, df_b, n, lookback, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, n, lookback, z_entry, z_exit, hold_max)

    zd = ind["zd"]
    valid = ind["valid"]

    idx = df_a.index
    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    zd_vals = zd.to_numpy()
    valid_vals = valid.to_numpy()

    n_bars = len(idx)
    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    el = np.zeros(n_bars, dtype=bool)
    xl = np.zeros(n_bars, dtype=bool)
    es = np.zeros(n_bars, dtype=bool)
    xs = np.zeros(n_bars, dtype=bool)

    for i in range(n_bars):
        z = zd_vals[i]
        ok = valid_vals[i]
        has_z = not np.isnan(z) if z is not None else False
        has_z = has_z and not (isinstance(z, float) and np.isnan(z))

        if position == 0:
            if has_z and ok:
                if z < -z_entry:
                    position = 1
                    bars_in_pos = 0
                    el[i] = True
                elif z > z_entry:
                    position = -1
                    bars_in_pos = 0
                    es[i] = True
        else:
            bars_in_pos += 1
            exit_signal = False
            if has_z:
                if abs(z) < z_exit:
                    exit_signal = True
                elif abs(z) > (z_entry + (1.0 if False else 0.0)):
                    pass
            # comprobación de stop de protección se hace abajo con z_stop equivalente
            if has_z and abs(z) >= z_exit and bars_in_pos >= hold_max:
                exit_signal = True

            if exit_signal:
                if position == 1:
                    xl[i] = True
                else:
                    xs[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(el, index=idx)
    exits_long = pd.Series(xl, index=idx)
    entries_short = pd.Series(es, index=idx)
    exits_short = pd.Series(xs, index=idx)

    return entries_long, exits_long, entries_short, exits_short