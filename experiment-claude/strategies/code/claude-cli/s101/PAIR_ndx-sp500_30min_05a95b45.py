import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),        # ventana para la desviacion tipica de d
    "n_imp": (2, 12, "int"),         # barras de acumulacion del impulso relativo
    "entry_k": (1.0, 4.0, "float"),  # umbral de entrada en "sigmas" del impulso
    "exit_frac": (0.3, 0.9, "float"),# fraccion del impulso inicial que debe revertirse
    "hold_max": (4, 20, "int"),      # barras maximas en posicion (30min c/u)
}

_SESSION_START_MIN = 13 * 60 + 30  # aprox 13:30 apertura contado EEUU (hora del feed)
_SESSION_END_MIN = 20 * 60         # aprox 20:00 cierre contado EEUU


def indicators(df_a, df_b, vol_n, n_imp, entry_k, exit_frac, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = np.log(close_a / close_a.shift(1))
    ret_b = np.log(close_b / close_b.shift(1))
    d = ret_a - ret_b  # retorno relativo de la barra (ndx - sp500)

    s = d.rolling(vol_n).std()
    impulse_sum = d.rolling(n_imp).sum()
    z = impulse_sum / (s * np.sqrt(n_imp))

    concentrated = d.abs() >= (impulse_sum.abs() / 2.0)

    minute_of_day = df_a.index.hour * 60 + df_a.index.minute
    in_session = pd.Series(
        (minute_of_day >= _SESSION_START_MIN) & (minute_of_day <= _SESSION_END_MIN),
        index=df_a.index,
    )

    out = pd.DataFrame(index=df_a.index)
    out["d"] = d
    out["s"] = s
    out["impulse_sum"] = impulse_sum
    out["z"] = z
    out["concentrated"] = concentrated
    out["in_session"] = in_session
    return out


def generate_signals(df_a, df_b, vol_n, n_imp, entry_k, exit_frac, hold_max):
    ind = indicators(df_a, df_b, vol_n, n_imp, entry_k, exit_frac, hold_max)

    d = ind["d"]
    z = ind["z"]
    impulse_sum = ind["impulse_sum"]
    valid = ind["in_session"] & ind["concentrated"] & z.notna() & d.notna()

    # spread barato -> largo spread (comprar ndx, vender sp500)
    raw_long = valid & (z < -entry_k)
    # spread caro -> corto spread (vender ndx, comprar sp500)
    raw_short = valid & (z > entry_k)

    n = len(d)
    idx = d.index

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    d_vals = d.to_numpy()
    impulse_vals = impulse_sum.to_numpy()
    raw_long_vals = raw_long.to_numpy()
    raw_short_vals = raw_short.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_i = -1
    initial_impulse = 0.0
    cum_since_entry = 0.0

    for i in range(n):
        if position == 0:
            if raw_long_vals[i]:
                position = 1
                entry_i = i
                initial_impulse = impulse_vals[i]
                cum_since_entry = 0.0
                entries_long[i] = True
            elif raw_short_vals[i]:
                position = -1
                entry_i = i
                initial_impulse = impulse_vals[i]
                cum_since_entry = 0.0
                entries_short[i] = True
        else:
            cum_since_entry += d_vals[i]
            bars_held = i - entry_i
            revertido = (
                np.sign(initial_impulse) * cum_since_entry
                <= -exit_frac * abs(initial_impulse)
            )
            if revertido or bars_held >= hold_max:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                entry_i = -1
                initial_impulse = 0.0
                cum_since_entry = 0.0

    entries_long_s = pd.Series(entries_long, index=idx)
    exits_long_s = pd.Series(exits_long, index=idx)
    entries_short_s = pd.Series(entries_short, index=idx)
    exits_short_s = pd.Series(exits_short, index=idx)

    return entries_long_s, exits_long_s, entries_short_s, exits_short_s