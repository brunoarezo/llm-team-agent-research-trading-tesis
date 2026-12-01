import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_short": (4, 20, "int"),
    "vol_long": (40, 280, "int"),
    "entry_pct": (0.70, 0.98, "float"),
    "exit_ratio": (0.6, 1.3, "float"),
    "max_hold": (6, 45, "int"),
}


def indicators(df, vol_short, vol_long, entry_pct, exit_ratio, max_hold):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    rv_short = log_ret.rolling(window=vol_short, min_periods=vol_short).std()
    rv_long = log_ret.rolling(window=vol_long, min_periods=vol_long).std()

    rv_ratio = rv_short / rv_long

    # Percentil rolling del ratio de varianza, calculado sobre ventana vol_long,
    # sin usar información futura (rolling simple, no centrado).
    rv_ratio_pct = rv_ratio.rolling(window=vol_long, min_periods=vol_long).rank(pct=True)

    # Mínimo rolling del cierre en las últimas vol_short barras (incluye la barra actual).
    rolling_min_close = close.rolling(window=vol_short, min_periods=vol_short).min()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["rv_short"] = rv_short
    out["rv_long"] = rv_long
    out["rv_ratio"] = rv_ratio
    out["rv_ratio_pct"] = rv_ratio_pct
    out["rolling_min_close"] = rolling_min_close
    out["close_above_min"] = close > rolling_min_close

    return out


def generate_signals(df, vol_short, vol_long, entry_pct, exit_ratio, max_hold):
    ind = indicators(df, vol_short, vol_long, entry_pct, exit_ratio, max_hold)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    rv_ratio = ind["rv_ratio"]
    rv_ratio_pct = ind["rv_ratio_pct"]
    close_above_min = ind["close_above_min"]

    # Condición de entrada evaluada en la barra t (datos cerrados), se ejecuta
    # en la apertura de t+1 mediante el desplazamiento de un índice al escribir
    # la señal en la posición t+1.
    cond_entry = (rv_ratio_pct > entry_pct) & close_above_min & rv_ratio.notna() & rv_ratio_pct.notna()

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            # Revisar si la barra anterior (t = i-1) cumplió la condición de
            # entrada; si es así, se entra en la apertura de la barra actual (t+1 = i).
            if i >= 1 and cond_entry.iloc[i - 1]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            current_ratio = rv_ratio.iloc[i]
            normalized = pd.notna(current_ratio) and (current_ratio < exit_ratio)
            timed_out = bars_in_pos >= max_hold

            if normalized or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0

    return entries, exits