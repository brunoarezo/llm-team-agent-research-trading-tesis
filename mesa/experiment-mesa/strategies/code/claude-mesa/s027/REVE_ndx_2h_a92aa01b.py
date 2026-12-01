import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w_banda": (10, 30, "int"),
    "er_max": (0.15, 0.45, "float"),
    "hold": (10, 25, "int"),
}


def indicators(df, w_banda, er_max, hold):
    close = df["close"]

    diffs = close.diff()
    abs_diffs = diffs.abs()

    # D = suma de |C_i - C_{i-1}| para i de t-9 a t (10 variaciones -> 10 barras de diff)
    d_sum = abs_diffs.rolling(window=10, min_periods=10).sum()

    # desplazamiento neto |C_t - C_{t-10}|
    net_disp = (close - close.shift(10)).abs()

    er = pd.Series(np.nan, index=df.index)
    valid_mask = d_sum.notna() & (d_sum != 0) & net_disp.notna()
    er[valid_mask] = net_disp[valid_mask] / d_sum[valid_mask]

    ret = close.pct_change()
    media = close.rolling(window=w_banda, min_periods=w_banda).mean()
    sigma = ret.rolling(window=w_banda, min_periods=w_banda).std()

    banda_inf = media - sigma

    out = pd.DataFrame(index=df.index)
    out["d_sum"] = d_sum
    out["net_disp"] = net_disp
    out["er"] = er
    out["media"] = media
    out["sigma"] = sigma
    out["banda_inf"] = banda_inf
    out["close"] = close

    return out


def generate_signals(df, w_banda, er_max, hold):
    ind = indicators(df, w_banda, er_max, hold)

    close = ind["close"]
    er = ind["er"]
    banda_inf = ind["banda_inf"]

    valid = er.notna() & banda_inf.notna()

    constante = close < banda_inf
    eje = er <= er_max

    signal = valid & constante & eje

    # la barra de 00:00 no puede ser barra de decision
    is_midnight = df.index.hour == 0
    signal = signal & (~is_midnight)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None

    signal_arr = signal.values
    midnight_arr = is_midnight

    i = 0
    while i < n:
        if not in_position:
            if signal_arr[i]:
                # se compra en la apertura de la barra inmediatamente siguiente operable
                entry_pos = i + 1
                while entry_pos < n and midnight_arr[entry_pos]:
                    entry_pos += 1
                if entry_pos < n:
                    entries.iloc[entry_pos] = True
                    in_position = True
                    entry_idx = entry_pos
        else:
            # salida por tenencia fija de hold barras desde la entrada,
            # ejecutada en la apertura de la barra inmediatamente posterior al vencimiento
            exit_target = entry_idx + hold
            exit_pos = exit_target + 1
            if exit_pos >= n:
                # no hay barra suficiente para cerrar dentro de la serie; se omite
                i += 1
                continue
            while exit_pos < n and midnight_arr[exit_pos]:
                exit_pos += 1
            if exit_pos < n:
                exits.iloc[exit_pos] = True
                in_position = False
                entry_idx = None
                i = exit_pos
                continue
        i += 1

    return entries, exits