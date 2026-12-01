import numpy as np
import pandas as pd

# Convención de instrumentos: df_a = xauusd (oro), df_b = xagusd (plata),
# en el mismo orden en que aparecen listados en "Instrumentos: xauusd, xagusd".
# "Largo el spread" = comprar A (oro) / vender B (plata).
# "Corto el spread" = vender A (oro) / comprar B (plata).

PARAM_SPACE = {
    "k": (5, 60, "int"),
    "lookback": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, k, lookback, entry_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Retorno acumulado sobre ventana fija k: estacionario por construcción,
    # no hereda la deriva de nivel del ratio oro/plata.
    ret_k_a = log_a - log_a.shift(k)
    ret_k_b = log_b - log_b.shift(k)

    # Divergencia de retorno: plata menos oro dentro de la misma ventana corta.
    d = ret_k_b - ret_k_a

    mean_d = d.rolling(lookback, min_periods=lookback).mean()
    std_d = d.rolling(lookback, min_periods=lookback).std(ddof=1)
    std_d_safe = std_d.replace(0.0, np.nan)

    z = (d - mean_d) / std_d_safe

    out = pd.DataFrame(
        {
            "ret_k_a": ret_k_a,
            "ret_k_b": ret_k_b,
            "d": d,
            "mean_d": mean_d,
            "std_d": std_d,
            "z": z,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, k, lookback, entry_z, hold_max):
    ind = indicators(df_a, df_b, k, lookback, entry_z, hold_max)
    z = ind["z"].to_numpy()
    n = len(z)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        if np.isnan(zi):
            continue
        prev_z = z[i - 1] if i > 0 else np.nan
        prev_valid = not np.isnan(prev_z)

        exited_here = False

        if position == 1:
            bars_in_pos += 1
            crossed_zero = prev_valid and prev_z > 0.0 and zi <= 0.0
            if crossed_zero or bars_in_pos >= hold_max:
                exits_long[i] = True
                position = 0
                bars_in_pos = 0
                exited_here = True
        elif position == -1:
            bars_in_pos += 1
            crossed_zero = prev_valid and prev_z < 0.0 and zi >= 0.0
            if crossed_zero or bars_in_pos >= hold_max:
                exits_short[i] = True
                position = 0
                bars_in_pos = 0
                exited_here = True

        if position == 0 and not exited_here:
            # Plata sobrerreacciona al alza relativa al oro dentro de la ventana:
            # spread caro -> largo (comprar oro / vender plata).
            if zi > entry_z:
                entries_long[i] = True
                position = 1
                bars_in_pos = 0
            # Plata sobrerreacciona a la baja relativa al oro dentro de la ventana:
            # spread barato -> corto (comprar plata / vender oro).
            elif zi < -entry_z:
                entries_short[i] = True
                position = -1
                bars_in_pos = 0

    idx = ind.index
    return (
        pd.Series(entries_long, index=idx),
        pd.Series(exits_long, index=idx),
        pd.Series(entries_short, index=idx),
        pd.Series(exits_short, index=idx),
    )