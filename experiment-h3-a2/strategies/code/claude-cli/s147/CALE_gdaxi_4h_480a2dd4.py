import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback_bars": (6, 30, "int"),
    "mom_cap": (0.02, 0.15, "float"),
    "tp_pct": (0.01, 0.08, "float"),
    "sl_pct": (0.01, 0.08, "float"),
}


def indicators(df, lookback_bars, mom_cap, tp_pct, sl_pct):
    close = df["close"]

    # Momentum acumulado de las lookback_bars previas (causal, solo pasado).
    mom = close.pct_change(lookback_bars)

    # Estructura de calendario del propio índice (metadato exógeno, no precio futuro).
    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    # Hora del último tramo de la sesión europea en la rejilla horaria de 4h:
    # es una propiedad fija de la rejilla temporal (conocida de antemano, como
    # el horario de cierre de un mercado), no una estadística sobre precios.
    session_close_hour = hour.max()
    is_day_close_bar = (hour == session_close_hour).astype(int)

    is_thursday_close = ((dow == 3) & (hour == session_close_hour)).astype(int)
    is_friday_close = ((dow == 4) & (hour == session_close_hour)).astype(int)

    out = pd.DataFrame(index=df.index)
    out["mom"] = mom
    out["dow"] = dow
    out["is_day_close_bar"] = is_day_close_bar
    out["is_thursday_close"] = is_thursday_close
    out["is_friday_close"] = is_friday_close
    return out


def generate_signals(df, lookback_bars, mom_cap, tp_pct, sl_pct):
    ind = indicators(df, lookback_bars, mom_cap, tp_pct, sl_pct)

    close = df["close"].to_numpy()
    mom = ind["mom"].to_numpy()
    thursday_close = ind["is_thursday_close"].to_numpy().astype(bool)
    friday_close = ind["is_friday_close"].to_numpy().astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan

    for i in range(n):
        if in_position:
            ret = (close[i] - entry_price) / entry_price
            hit_tp = ret >= tp_pct
            hit_sl = ret <= -sl_pct
            calendar_exit = friday_close[i]

            if hit_tp or hit_sl or calendar_exit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
        else:
            if thursday_close[i] and not np.isnan(mom[i]) and abs(mom[i]) <= mom_cap:
                entries[i] = True
                in_position = True
                entry_price = close[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits