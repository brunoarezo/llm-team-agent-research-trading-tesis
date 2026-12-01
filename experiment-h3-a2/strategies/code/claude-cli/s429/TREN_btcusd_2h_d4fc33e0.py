import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "mom_len": (10, 200, "int"),
    "vol_len": (20, 450, "int"),
    "z_entry": (0.2, 2.5, "float"),
    "z_exit": (-0.6, 0.6, "float"),
    "hold_bars": (10, 200, "int"),
}


def indicators(df, mom_len, vol_len, z_entry, z_exit, hold_bars):
    close = df["close"].astype(float)
    log_close = np.log(close)

    # Retorno acumulado en log sobre mom_len barras
    cum_log_ret = log_close - log_close.shift(mom_len)

    # Volatilidad realizada de retornos log de 1 barra, sobre vol_len barras
    log_ret_1 = log_close - log_close.shift(1)
    realized_vol = log_ret_1.rolling(window=vol_len, min_periods=vol_len).std(ddof=0)

    # Escalar la volatilidad al horizonte del momentum
    scaled_vol = realized_vol * math.sqrt(mom_len)

    # Señal: t-estadístico de la deriva (momentum ajustado por riesgo)
    signal = cum_log_ret / scaled_vol.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["cum_log_ret"] = cum_log_ret
    out["realized_vol"] = realized_vol
    out["scaled_vol"] = scaled_vol
    out["signal"] = signal

    return out


def generate_signals(df, mom_len, vol_len, z_entry, z_exit, hold_bars):
    ind = indicators(df, mom_len, vol_len, z_entry, z_exit, hold_bars)
    signal = ind["signal"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    sig_vals = signal.to_numpy()

    for i in range(n):
        s = sig_vals[i]

        if in_position:
            bars_in_position += 1
            s_valid = not np.isnan(s)
            exit_by_signal = s_valid and (s < z_exit)
            exit_by_time = bars_in_position >= hold_bars
            if exit_by_signal or exit_by_time:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if not np.isnan(s) and s > z_entry:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0

    return entries, exits