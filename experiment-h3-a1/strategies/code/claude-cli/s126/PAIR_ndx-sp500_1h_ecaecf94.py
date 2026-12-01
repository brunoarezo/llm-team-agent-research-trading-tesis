import numpy as np
import pandas as pd

PARAM_SPACE = {
    "acc_bars": (5, 60, "int"),       # barras para acumular el spread de retornos log
    "acc_window": (20, 200, "int"),   # ventana para la desviacion del spread acumulado
    "k": (1.0, 3.0, "float"),         # multiplicador del umbral de desviaciones
    "act_gap": (0.05, 1.0, "float"),  # exceso de actividad relativa exigido
    "hold_max": (5, 100, "int"),      # barras maximas en posicion
}


def indicators(df_a, df_b, acc_bars, acc_window, k, act_gap, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]
    vol_a = df_a["volume"]
    vol_b = df_b["volume"]

    # Retornos logaritmicos barra a barra (solo info pasada: shift(1))
    r_a = np.log(close_a / close_a.shift(1))
    r_b = np.log(close_b / close_b.shift(1))
    diff = r_a - r_b

    # Spread acumulado de desplazamiento relativo sobre las ultimas acc_bars barras
    s = diff.rolling(acc_bars).sum()
    s_std = s.rolling(acc_window).std()

    # Actividad relativa por tics/volumen de cada instrumento frente a su propia media
    vol_a_ma = vol_a.rolling(acc_bars).mean()
    vol_b_ma = vol_b.rolling(acc_bars).mean()
    rel_a = vol_a / vol_a_ma
    rel_b = vol_b / vol_b_ma
    a_t = rel_a / rel_b

    upper_th = k * s_std
    lower_th = -k * s_std
    act_hi = 1.0 + act_gap
    act_lo = 1.0 / (1.0 + act_gap)

    out = pd.DataFrame(index=df_a.index)
    out["r_a"] = r_a
    out["r_b"] = r_b
    out["s"] = s
    out["s_std"] = s_std
    out["rel_a"] = rel_a
    out["rel_b"] = rel_b
    out["a_t"] = a_t
    out["upper_th"] = upper_th
    out["lower_th"] = lower_th
    out["act_hi"] = act_hi
    out["act_lo"] = act_lo
    return out


def generate_signals(df_a, df_b, acc_bars, acc_window, k, act_gap, hold_max):
    ind = indicators(df_a, df_b, acc_bars, acc_window, k, act_gap, hold_max)

    s = ind["s"]
    s_std = ind["s_std"]
    a_t = ind["a_t"]

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    act_hi = 1.0 + act_gap
    act_lo = 1.0 / (1.0 + act_gap)

    position = 0  # 0 = plano, 1 = largo spread (largo A / corto B), -1 = corto spread
    bars_in_pos = 0
    prev_s = np.nan

    s_vals = s.values
    s_std_vals = s_std.values
    a_vals = a_t.values

    for i in range(n):
        si = s_vals[i]
        si_std = s_std_vals[i]
        ai = a_vals[i]
        valid = not (np.isnan(si) or np.isnan(si_std) or np.isnan(ai))

        if position == 0:
            if valid:
                if si > k * si_std and ai > act_hi:
                    entries_short[idx[i]] = True
                    position = -1
                    bars_in_pos = 0
                elif si < -k * si_std and ai < act_lo:
                    entries_long[idx[i]] = True
                    position = 1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            crossed_zero = False
            if not np.isnan(prev_s) and not np.isnan(si):
                if (prev_s < 0 and si >= 0) or (prev_s > 0 and si <= 0):
                    crossed_zero = True

            if crossed_zero or bars_in_pos >= hold_max:
                if position == 1:
                    exits_long[idx[i]] = True
                else:
                    exits_short[idx[i]] = True
                position = 0
                bars_in_pos = 0

        if not np.isnan(si):
            prev_s = si

    return entries_long, exits_long, entries_short, exits_short