import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (10, 80, "int"),
    "k": (1.0, 3.0, "float"),
    "hold_bars": (2, 24, "int"),
    "recover_frac": (0.3, 0.9, "float"),
}


def _log_returns(df):
    close = df["close"]
    prev_close = close.shift(1)
    r = np.log(close / prev_close)
    return r


def indicators(df_a, df_b, lookback, k, hold_bars, recover_frac):
    # Convención: A = ndx, B = sp500 (según orden documentado del par)
    r_a = _log_returns(df_a)
    r_b = _log_returns(df_b)

    d = r_a - r_b  # r_ndx - r_sp

    dev = d.rolling(window=lookback, min_periods=lookback).std()

    same_direction = np.sign(r_a) == np.sign(r_b)
    # evitar que barras planas (retorno cero en alguna pata) cuenten como "misma dirección"
    same_direction = same_direction & (r_a != 0) & (r_b != 0)

    threshold = k * dev

    cheap = (d < -threshold) & same_direction  # ndx rezagado -> largo spread (compra ndx, vende sp500)
    expensive = (d > threshold) & same_direction  # ndx adelantado -> corto spread

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["d"] = d
    out["dev"] = dev
    out["threshold"] = threshold
    out["same_direction"] = same_direction
    out["cheap_raw"] = cheap
    out["expensive_raw"] = expensive
    return out


def generate_signals(df_a, df_b, lookback, k, hold_bars, recover_frac):
    ind = indicators(df_a, df_b, lookback, k, hold_bars, recover_frac)
    d = ind["d"]
    cheap_raw = ind["cheap_raw"].fillna(False)
    expensive_raw = ind["expensive_raw"].fillna(False)

    n = len(df_a)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    d_values = d.values
    cheap_values = cheap_raw.values
    expensive_values = expensive_raw.values

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0
    entry_d = 0.0
    cum_d_since_entry = 0.0

    for i in range(n):
        d_i = d_values[i]
        is_nan_d = np.isnan(d_i)

        if position == 0:
            if not is_nan_d and cheap_values[i]:
                entries_long.iloc[i] = True
                position = 1
                bars_in_trade = 0
                entry_d = d_i
                cum_d_since_entry = 0.0
            elif not is_nan_d and expensive_values[i]:
                entries_short.iloc[i] = True
                position = -1
                bars_in_trade = 0
                entry_d = d_i
                cum_d_since_entry = 0.0
        else:
            bars_in_trade += 1
            if not is_nan_d:
                cum_d_since_entry += d_i

            do_exit = False
            if bars_in_trade >= hold_bars:
                do_exit = True
            else:
                # recuperación parcial del diferencial inicial:
                # posición larga se abrió con entry_d negativo (spread barato);
                # se recupera cuando la suma acumulada de d posteriores compensa
                # recover_frac de esa dislocación inicial.
                if position == 1 and entry_d < 0:
                    target = recover_frac * (-entry_d)
                    if cum_d_since_entry >= target:
                        do_exit = True
                elif position == -1 and entry_d > 0:
                    target = recover_frac * (-entry_d)  # entry_d>0 -> target negativo
                    if cum_d_since_entry <= target:
                        do_exit = True

            if do_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0
                entry_d = 0.0
                cum_d_since_entry = 0.0

    return entries_long, exits_long, entries_short, exits_short