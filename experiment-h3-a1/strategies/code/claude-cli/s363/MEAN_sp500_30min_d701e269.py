import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_corto": (10, 40, "int"),
    "ma_largo": (60, 300, "int"),
    "z_entrada": (1.2, 3.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "hold_max": (4, 30, "int"),
}


def indicators(df, ma_corto, ma_largo, z_entrada, z_stop, hold_max):
    close = df["close"]

    ma_corto_s = close.rolling(ma_corto).mean()
    ma_largo_s = close.rolling(ma_largo).mean()

    log_ret = np.log(close / close.shift(1))
    desv = log_ret.rolling(ma_corto).std()

    z = (close - ma_corto_s) / (desv * close)

    last_ret = close.pct_change(1)

    out = pd.DataFrame(index=df.index)
    out["ma_corto"] = ma_corto_s
    out["ma_largo"] = ma_largo_s
    out["desv"] = desv
    out["z"] = z
    out["last_ret"] = last_ret
    return out


def generate_signals(df, ma_corto, ma_largo, z_entrada, z_stop, hold_max):
    ind = indicators(df, ma_corto, ma_largo, z_entrada, z_stop, hold_max)
    close = df["close"]
    z = ind["z"]
    ma_largo_s = ind["ma_largo"]
    last_ret = ind["last_ret"]

    valid = z.notna() & ma_largo_s.notna() & last_ret.notna()

    long_condition = (
        valid
        & (z <= -z_entrada)
        & (close > ma_largo_s)
        & (last_ret < 0)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    z_vals = z.values
    cond_vals = long_condition.values
    valid_vals = valid.values

    for i in range(n):
        if not in_position:
            if cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            zi = z_vals[i]
            z_ok = valid_vals[i]

            exit_now = False
            if z_ok and zi >= 0:
                exit_now = True
            elif bars_in_trade >= hold_max:
                exit_now = True
            elif z_ok and zi <= -z_stop:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0

    return entries, exits