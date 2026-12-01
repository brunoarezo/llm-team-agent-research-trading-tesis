import pandas as pd
import numpy as np

PARAM_SPACE = {
    "m": (8, 30, "int"),
    "d": (1, 5, "int"),
    "hold": (2, 12, "int"),
}

# Horas de broker FIJAS en las que se permite operar (cierran en sesion de
# contado de NY: 13:00 y 17:00 NY con horas de broker = NY + 7).
_ALLOWED_ENTRY_HOURS = (16, 20)
_HARD_CAP_BARS = 12
_UNTRADABLE_EXIT_HOUR = 0
_POSTPONED_EXIT_HOUR = 4


def indicators(df, m, d, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    o_len = max(m - d, 1)

    # Tramo viejo O = t-m .. t-d-1  (ventana de o_len barras que termina en t-d-1)
    low_min_O = low.shift(d + 1).rolling(o_len).min()
    high_max_O = high.shift(d + 1).rolling(o_len).max()

    # Tramo de estancamiento S = t-d .. t-1  (ventana de d barras que termina en t-1)
    low_min_S = low.shift(1).rolling(d).min()
    close_max_S = close.shift(1).rolling(d).max()

    mid_O = (high_max_O + low_min_O) / 2.0

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["low_min_O"] = low_min_O
    out["high_max_O"] = high_max_O
    out["mid_O"] = mid_O
    out["low_min_S"] = low_min_S
    out["close_max_S"] = close_max_S
    out["broker_hour"] = hour
    out["cond1_no_new_low"] = (low_min_S > low_min_O).astype(float)
    out["cond2_deprimido"] = (close_max_S < mid_O).astype(float)
    out["cond3_ruptura"] = ((close > close_max_S) & (close > df["open"])).astype(float)
    out["cond4_horario"] = hour.isin(_ALLOWED_ENTRY_HOURS).astype(float)
    return out


def generate_signals(df, m, d, hold):
    ind = indicators(df, m, d, hold)

    cond1 = ind["cond1_no_new_low"] > 0.5
    cond2 = ind["cond2_deprimido"] > 0.5
    cond3 = ind["cond3_ruptura"] > 0.5
    cond4 = ind["cond4_horario"] > 0.5

    raw_entry = (cond1 & cond2 & cond3 & cond4).fillna(False).to_numpy()
    low_min_O = ind["low_min_O"].to_numpy()
    hour = ind["broker_hour"].to_numpy()
    close = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    pending_exit = False
    entry_invalidation_level = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            if pending_exit:
                # Esta barra es la de postergacion (04:00): sale si o si.
                exits[i] = True
                in_position = False
                pending_exit = False
                bars_held = 0
                entry_invalidation_level = np.nan
                continue

            bars_held += 1

            do_exit = False
            # (a) salida por tiempo
            if bars_held >= hold:
                do_exit = True
            # (b) salida por invalidacion: nuevo minimo respecto a O
            if not np.isnan(entry_invalidation_level) and close[i] < entry_invalidation_level:
                do_exit = True
            # (c) tope duro
            if bars_held >= _HARD_CAP_BARS:
                do_exit = True

            if do_exit:
                if hour[i] == _UNTRADABLE_EXIT_HOUR:
                    # Posterga la salida al cierre de la barra de 04:00.
                    pending_exit = True
                else:
                    exits[i] = True
                    in_position = False
                    bars_held = 0
                    entry_invalidation_level = np.nan
        else:
            if raw_entry[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
                entry_invalidation_level = low_min_O[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s