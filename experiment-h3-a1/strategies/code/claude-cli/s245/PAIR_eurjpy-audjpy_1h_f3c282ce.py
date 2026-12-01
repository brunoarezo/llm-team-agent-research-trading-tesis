import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_z": (50, 250, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.0, "float"),
    "hold_max": (10, 100, "int"),
    "corr_min": (0.3, 0.9, "float"),
}


def indicators(df_a, df_b, n_z, z_in, z_out, hold_max, corr_min):
    # df_a = eurjpy, df_b = audjpy. Ambos comparten el yen como divisa
    # cotizada, así que el spread log(a)-log(b) cancela el factor yen y
    # deja como residuo la relación euraud implícita.
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)

    sma_r = r.rolling(window=n_z, min_periods=n_z).mean()
    std_r = r.rolling(window=n_z, min_periods=n_z).std(ddof=0)

    e = r - sma_r
    z = e / std_r.replace(0.0, np.nan)

    ret_a = np.log(close_a) - np.log(close_a.shift(1))
    ret_b = np.log(close_b) - np.log(close_b.shift(1))
    corr = ret_a.rolling(window=n_z, min_periods=n_z).corr(ret_b)

    hour = pd.Series(df_a.index.hour, index=df_a.index)
    session_ok = (hour >= 7) & (hour <= 20)

    out = pd.DataFrame(
        {
            "r": r,
            "sma_r": sma_r,
            "std_r": std_r,
            "e": e,
            "z": z,
            "corr": corr,
            "session_ok": session_ok,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_z, z_in, z_out, hold_max, corr_min):
    ind = indicators(df_a, df_b, n_z, z_in, z_out, hold_max, corr_min)

    z_vals = ind["z"].values
    corr_vals = ind["corr"].values
    session_vals = ind["session_ok"].values
    idx = ind.index
    n = len(idx)

    # Salida de protección fija: si |z| supera este umbral la relación
    # se considera rota (cambio de régimen), no reversión.
    z_stop = 4.0

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    # Máquina de estados: se necesita para contar barras en posición
    # (hold_max) y para no reevaluar entradas mientras el spread está
    # abierto. position: 0 = plano, 1 = largo el spread (compra eurjpy /
    # vende audjpy), -1 = corto el spread.
    position = 0
    bars_held = 0

    for i in range(n):
        zi = z_vals[i]
        ci = corr_vals[i]
        si = session_vals[i]
        valid = not (np.isnan(zi) or np.isnan(ci))

        if position == 0:
            if valid and si and (ci > corr_min):
                if zi < -z_in:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_held = 0
                elif zi > z_in:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_held = 0
        else:
            bars_held += 1
            do_exit = False
            if valid:
                if abs(zi) < z_out:
                    do_exit = True
                elif abs(zi) > z_stop:
                    do_exit = True
            if bars_held >= hold_max:
                do_exit = True

            if do_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_held = 0

    return entries_long, exits_long, entries_short, exits_short