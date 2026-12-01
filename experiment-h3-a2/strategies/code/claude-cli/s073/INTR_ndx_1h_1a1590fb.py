import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (6, 14, "int"),     # hora (0-23) tras la cual se busca la primera barra del lunes
    "tramo_n": (1, 8, "int"),            # nº de barras finales del viernes usadas para medir el retorno
    "hold_bars": (2, 20, "int"),         # barras máximas en la posición
    "tp_atr": (0.5, 4.0, "float"),       # múltiplo de ATR(24) para el take-profit anticipado
}


def indicators(df, hora_apertura, tramo_n, hold_bars, tp_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    date = df.index.normalize()
    hour = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)  # lunes=0 ... viernes=4

    # Retorno de las últimas `tramo_n` barras, calculado de forma causal en cada barra
    rolling_ret = close.pct_change(tramo_n)

    # Valor de ese retorno en la última barra de cada sesión (día calendario)
    tmp = pd.DataFrame({"date": date, "rolling_ret": rolling_ret}, index=df.index)
    day_last = tmp.groupby("date")["rolling_ret"].last()
    # Se desplaza una sesión: el valor disponible en el día D es el de la sesión anterior
    # (viernes cuando D es lunes), nunca el del propio día en curso.
    prev_day_last = day_last.shift(1)
    friday_tail_ret = pd.Series(prev_day_last.reindex(date).values, index=df.index)

    # ATR(24) causal (Wilder simplificado con media móvil simple)
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr24 = tr.rolling(window=24, min_periods=24).mean()

    # Primera barra del lunes cuya hora supera `hora_apertura`
    is_monday = dow == 0
    hour_ok = hour > hora_apertura
    candidate = is_monday & hour_ok
    cum_candidate = candidate.groupby(date).cumsum()
    first_candidate = candidate & (cum_candidate == 1)

    out = pd.DataFrame(index=df.index)
    out["rolling_ret_tramo"] = rolling_ret
    out["friday_tail_ret"] = friday_tail_ret
    out["atr24"] = atr24
    out["first_candidate"] = first_candidate.astype(float)
    return out


def generate_signals(df, hora_apertura, tramo_n, hold_bars, tp_atr):
    ind = indicators(df, hora_apertura, tramo_n, hold_bars, tp_atr)
    close = df["close"]
    n = len(df)

    friday_tail_ret = ind["friday_tail_ret"].to_numpy()
    atr24 = ind["atr24"].to_numpy()
    first_candidate = ind["first_candidate"].to_numpy().astype(bool)
    close_vals = close.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            ret_since_entry = (close_vals[i] / entry_price) - 1.0

            hit_tp = False
            if not np.isnan(entry_atr) and entry_price != 0:
                tp_level = tp_atr * (entry_atr / entry_price)
                hit_tp = ret_since_entry >= tp_level

            hit_time = bars_in_trade >= hold_bars

            if hit_tp or hit_time:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
            continue

        if first_candidate[i]:
            tail_ret = friday_tail_ret[i]
            if not np.isnan(tail_ret) and tail_ret < 0:
                entries[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr24[i]
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits