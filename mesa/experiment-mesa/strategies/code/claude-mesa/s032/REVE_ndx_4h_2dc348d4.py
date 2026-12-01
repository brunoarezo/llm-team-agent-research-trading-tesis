import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "d_min": (0.3, 2.0, "float"),
    "conc": (0.3, 0.95, "float"),
    "hold_max": (2, 12, "int"),
}


def indicators(df, d_min, conc, hold_max):
    close = df["close"]
    idx = df.index

    # log-retorno de cada barra (cierre a cierre, sin informacion futura)
    log_close = np.log(close)
    r = log_close.diff()

    hour = pd.Series(idx.hour, index=idx)

    is_h20 = hour == 20
    prev_hour1 = hour.shift(1)
    prev_hour2 = hour.shift(2)
    # exige que las tres barras (12,16,20) del mismo dia esten contiguas en el indice
    valid_seq = is_h20 & (prev_hour1 == 16) & (prev_hour2 == 12)

    r20 = r.where(is_h20)
    r16 = r.shift(1).where(is_h20)
    r12 = r.shift(2).where(is_h20)

    D = (r12 + r16 + r20).where(valid_seq)
    conc_lhs = (r16 + r20).where(valid_seq)

    # scale[d] = media de |D| de los 40 dias anteriores (excluye el dia actual)
    d_values = D.dropna()
    scale_on_days = (
        d_values.abs().rolling(window=40, min_periods=40).mean().shift(1)
    )
    scale = pd.Series(np.nan, index=idx)
    scale.loc[scale_on_days.index] = scale_on_days.values

    # media de los 12 cierres anteriores a la barra en curso (sin incluirla)
    ma12_close = close.rolling(window=12, min_periods=12).mean().shift(1)

    out = pd.DataFrame(
        {
            "r": r,
            "D": D,
            "scale": scale,
            "conc_lhs": conc_lhs,
            "ma12_close": ma12_close,
        },
        index=idx,
    )
    return out


def generate_signals(df, d_min, conc, hold_max):
    ind = indicators(df, d_min, conc, hold_max)

    idx = df.index
    n = len(idx)
    hour = idx.hour.to_numpy()
    close = df["close"].to_numpy()
    ma12 = ind["ma12_close"].to_numpy()
    D = ind["D"].to_numpy()
    scale = ind["scale"].to_numpy()
    conc_lhs = ind["conc_lhs"].to_numpy()

    valid = (~np.isnan(D)) & (~np.isnan(scale))
    cond_entry = np.zeros(n, dtype=bool)
    cond_entry[valid] = (
        (D[valid] < -d_min * scale[valid])
        & (conc_lhs[valid] <= conc * D[valid])
    )
    # la condicion de entrada solo puede darse en barras de hora 20, que son operables
    cond_entry = cond_entry & (hour == 20)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    position_open = False
    entry_idx = -1
    pending_exit = False

    for i in range(n):
        if position_open:
            operable = hour[i] != 0
            time_exit = (i - entry_idx) >= hold_max
            price_exit = (not np.isnan(ma12[i])) and (close[i] >= ma12[i])
            if operable:
                if time_exit or price_exit or pending_exit:
                    exits[i] = True
                    position_open = False
                    pending_exit = False
            else:
                if time_exit or price_exit:
                    pending_exit = True
        else:
            if cond_entry[i]:
                entries[i] = True
                position_open = True
                entry_idx = i
                pending_exit = False

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)
    return entries, exits