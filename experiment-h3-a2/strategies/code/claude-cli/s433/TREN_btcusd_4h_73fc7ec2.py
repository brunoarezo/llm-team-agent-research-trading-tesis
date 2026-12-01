import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ema_len": (15, 150, "int"),
    "mom_len": (5, 40, "int"),
    "mom_z": (0.0, 1.5, "float"),
    "act_len": (4, 25, "int"),
    "quit_mult": (0.5, 1.2, "float"),
}


def indicators(df, ema_len, mom_len, mom_z, act_len, quit_mult):
    close = df["close"]
    volume = df["volume"]

    ema = close.ewm(span=ema_len, adjust=False).mean()

    log_ret = np.log(close / close.shift(1))
    vol_100 = log_ret.rolling(100, min_periods=20).std()
    vol_scaled = vol_100 * math.sqrt(mom_len)

    raw_mom = close / close.shift(mom_len) - 1.0
    mom_norm = raw_mom / vol_scaled.replace(0.0, np.nan)

    vol_act = volume.rolling(act_len, min_periods=1).mean()
    vol_med200 = volume.rolling(200, min_periods=50).median()

    impulse_up = (close > ema) & (mom_norm > mom_z)
    wide_tape = vol_act > vol_med200
    dry_tape = vol_act < (quit_mult * vol_med200)
    trend_break = close < ema

    out = pd.DataFrame(index=df.index)
    out["ema"] = ema
    out["mom_norm"] = mom_norm
    out["vol_act"] = vol_act
    out["vol_med200"] = vol_med200
    out["impulse_up"] = impulse_up
    out["wide_tape"] = wide_tape
    out["dry_tape"] = dry_tape
    out["trend_break"] = trend_break
    return out


def generate_signals(df, ema_len, mom_len, mom_z, act_len, quit_mult):
    ind = indicators(df, ema_len, mom_len, mom_z, act_len, quit_mult)

    entry_signal = (ind["impulse_up"] & ind["wide_tape"]).fillna(False)
    exit_signal = (ind["dry_tape"] | ind["trend_break"]).fillna(False)

    entries = entry_signal.shift(1).fillna(False).astype(bool)
    exits = exit_signal.shift(1).fillna(False).astype(bool)

    return entries, exits