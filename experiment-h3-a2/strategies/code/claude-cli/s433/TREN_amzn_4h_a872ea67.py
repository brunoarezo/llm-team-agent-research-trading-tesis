import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mom_window": (5, 20, "int"),
    "vol_window": (10, 60, "int"),
    "entry_z": (0.5, 1.5, "float"),
    "exit_z": (-0.5, 0.25, "float"),
    "max_hold": (5, 20, "int"),
}


def indicators(df, mom_window, vol_window, entry_z, exit_z, max_hold):
    open_ = df["open"]
    close = df["close"]

    # Retorno intradía (apertura -> cierre), excluye el hueco overnight
    intraday_ret = np.log(close / open_)

    # Señal de momentum: suma de retornos intradía recientes
    mom_sum = intraday_ret.rolling(mom_window, min_periods=mom_window).sum()

    # Volatilidad del retorno intradía
    intraday_vol = intraday_ret.rolling(vol_window, min_periods=vol_window).std()

    # Señal normalizada por volatilidad (z-score del momentum intradía)
    safe_vol = intraday_vol.replace(0, np.nan)
    signal_z = mom_sum / safe_vol

    out = pd.DataFrame(index=df.index)
    out["intraday_ret"] = intraday_ret
    out["mom_sum"] = mom_sum
    out["intraday_vol"] = intraday_vol
    out["signal_z"] = signal_z
    return out


def generate_signals(df, mom_window, vol_window, entry_z, exit_z, max_hold):
    ind = indicators(df, mom_window, vol_window, entry_z, exit_z, max_hold)

    open_ = df["open"]
    close = df["close"]
    signal_z = ind["signal_z"]
    intraday_vol = ind["intraday_vol"]
    bar_bullish = close > open_

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    vol_at_entry = np.nan

    sig_vals = signal_z.to_numpy()
    vol_vals = intraday_vol.to_numpy()
    bull_vals = bar_bullish.to_numpy()

    for i in range(n):
        s = sig_vals[i]
        v = vol_vals[i]
        bull = bull_vals[i]

        if not in_position:
            if (
                not np.isnan(s)
                and not np.isnan(v)
                and s > entry_z
                and bull
            ):
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
                vol_at_entry = v
        else:
            bars_held += 1
            exit_signal = False

            if not np.isnan(s) and s < exit_z:
                exit_signal = True

            if (
                not exit_signal
                and not np.isnan(v)
                and not np.isnan(vol_at_entry)
                and vol_at_entry > 0
                and v > 2.0 * vol_at_entry
            ):
                exit_signal = True

            if not exit_signal and bars_held >= max_hold:
                exit_signal = True

            if exit_signal:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                vol_at_entry = np.nan

    return entries, exits