import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (50, 500, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_stop": (2.5, 6.0, "float"),
    "hold_bars": (24, 240, "int"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_stop, hold_bars):
    # df_a = ndx, df_b = sp500
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_spread = np.log(close_a) - np.log(close_b)

    media = log_spread.rolling(window=ventana, min_periods=ventana).mean()
    sd = log_spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    sd_safe = sd.replace(0.0, np.nan)

    z = (log_spread - media) / sd_safe

    # Se desplaza una barra: la decisión en la barra t usa el z calculado
    # con información disponible hasta el cierre de la barra t-1.
    z_decision = z.shift(1)
    z_prev_decision = z_decision.shift(1)

    out = pd.DataFrame(index=idx)
    out["log_spread"] = log_spread
    out["media"] = media
    out["sd"] = sd
    out["z"] = z
    out["z_decision"] = z_decision
    out["z_prev_decision"] = z_prev_decision
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_stop, hold_bars):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_stop, hold_bars)
    idx = ind.index
    n = len(idx)

    # Se leen como arrays nuevos (solo lectura); las salidas se escriben
    # sobre arrays de booleanos recién asignados, nunca sobre vistas.
    z = ind["z_decision"].to_numpy(copy=True)
    z_prev = ind["z_prev_decision"].to_numpy(copy=True)

    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread (compra ndx / vende sp500), -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z[i]
        zpi = z_prev[i]

        if position == 0:
            if not (np.isnan(zi) or np.isnan(zpi)):
                fresh = abs(zi) > abs(zpi)  # dislocación abriéndose, no ya cerrada
                if fresh and zi < -umbral_entrada:
                    entries_long[i] = True
                    position = 1
                    bars_in_pos = 0
                elif fresh and zi > umbral_entrada:
                    entries_short[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            do_exit = False

            if not np.isnan(zi):
                if position == 1 and zi >= 0.0:
                    do_exit = True
                elif position == -1 and zi <= 0.0:
                    do_exit = True
                elif abs(zi) > umbral_stop:
                    do_exit = True

            if bars_in_pos >= hold_bars:
                do_exit = True

            if do_exit:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                bars_in_pos = 0

    entries_long = pd.Series(entries_long, index=idx)
    exits_long = pd.Series(exits_long, index=idx)
    entries_short = pd.Series(entries_short, index=idx)
    exits_short = pd.Series(exits_short, index=idx)

    return entries_long, exits_long, entries_short, exits_short