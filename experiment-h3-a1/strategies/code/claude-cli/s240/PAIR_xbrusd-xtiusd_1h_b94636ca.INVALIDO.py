import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "V": (10, 100, "int"),      # ventana SMA del volumen para detectar el choque de tics
    "M": (5, 60, "int"),        # barras atras para medir el cambio del diferencial dD
    "s": (1.5, 4.0, "float"),   # umbral de choque de volumen en la pata activa
    "g": (0.5, 3.0, "float"),   # multiplicador de STD(dD,200) para disparar entrada
    "H": (10, 150, "int"),      # barras maximas en posicion antes de salir por tiempo
}


def indicators(df_a, df_b, V, M, s, g, H):
    close_a = df_a["close"]
    close_b = df_b["close"]
    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    sma_vol_a = vol_a.rolling(V, min_periods=V).mean()
    sma_vol_b = vol_b.rolling(V, min_periods=V).mean()

    a = vol_a / sma_vol_a
    b = vol_b / sma_vol_b

    ratio_max = np.maximum(a, b)
    ratio_min = np.minimum(a, b)

    # choque asimetrico: una pata se dispara, la otra sigue tranquila
    quiet_leg_threshold = 1.2
    shock = (ratio_max > s) & (ratio_min < quiet_leg_threshold)

    D = np.log(close_a) - np.log(close_b)
    dD = D - D.shift(M)

    std_dD = dD.rolling(200, min_periods=200).std()

    upper_threshold = g * std_dD
    lower_threshold = -g * std_dD

    out = pd.DataFrame(index=df_a.index)
    out["a"] = a
    out["b"] = b
    out["ratio_max"] = ratio_max
    out["ratio_min"] = ratio_min
    out["shock"] = shock.astype(bool)
    out["D"] = D
    out["dD"] = dD
    out["std_dD"] = std_dD
    out["upper_threshold"] = upper_threshold
    out["lower_threshold"] = lower_threshold

    return out


def generate_signals(df_a, df_b, V, M, s, g, H):
    ind = indicators(df_a, df_b, V, M, s, g, H)

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    shock = ind["shock"].to_numpy()
    dD = ind["dD"].to_numpy()
    upper = ind["upper_threshold"].to_numpy()
    lower = ind["lower_threshold"].to_numpy()

    position = 0  # 0 = plano, 1 = largo el spread (A caro/B barato invertido), -1 = corto el spread
    entry_dD = 0.0
    bars_in_trade = 0

    for i in range(n):
        d_i = dD[i]
        u_i = upper[i]
        l_i = lower[i]
        sh_i = shock[i]

        if not (np.isfinite(d_i) and np.isfinite(u_i) and np.isfinite(l_i)):
            continue

        if position == 0:
            if sh_i and d_i > u_i:
                # spread caro (dD se disparo al alza) -> corto el spread: corto xbrusd, largo xtiusd
                entries_short.iloc[i] = True
                position = -1
                entry_dD = d_i
                bars_in_trade = 0
            elif sh_i and d_i < l_i:
                # spread barato (dD se hundio) -> largo el spread: largo xbrusd, corto xtiusd
                entries_long.iloc[i] = True
                position = 1
                entry_dD = d_i
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            retraced = abs(d_i) < abs(entry_dD) / 2.0
            timed_out = bars_in_trade >= H

            if retraced or timed_out:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                entry_dD = 0.0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short