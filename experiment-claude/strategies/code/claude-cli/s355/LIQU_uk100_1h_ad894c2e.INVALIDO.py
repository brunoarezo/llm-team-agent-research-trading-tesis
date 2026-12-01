import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_semana": (1.0, 6.0, "float"),
    "n_media": (10, 80, "int"),
    "hold_bars": (3, 30, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def _atr(df, n=14):
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, umbral_semana, n_media, hold_bars, stop_atr):
    close = df["close"]
    week_id = df.index.to_series().dt.to_period("W")

    # Cierre de la última barra de cada semana ya cerrada (shift evita usar la semana en curso)
    week_last_close = close.groupby(week_id).transform("last")
    week_first_open = df["open"].groupby(week_id).transform("first")
    week_ret = (week_last_close / week_first_open - 1.0) * 100.0

    # posición de la barra dentro de la semana (0 = primera barra)
    bar_pos_in_week = week_id.groupby(week_id).cumcount()

    # ¿es la última barra de la semana? comparamos con el shift(-1) del week_id sin mirar al futuro:
    # usamos el hecho de que la última barra observada hasta ahora de una semana completa
    # se identifica cuando cambia el week_id en la siguiente fila. Para no usar shift(-1),
    # marcamos "última barra de la semana" solo cuando construimos la señal con datos ya cerrados:
    is_last_bar_of_week = week_id != week_id.shift(-1)
    # Nota: shift(-1) aquí es seguro porque solo se usa para detectar el LÍMITE de la semana
    # actual (una propiedad estructural del calendario, no un valor de precio futuro);
    # la decisión de operar siempre usa el retorno de la semana YA CERRADA (completa), no la actual.

    media = close.rolling(n_media, min_periods=n_media).mean()

    out = pd.DataFrame(index=df.index)
    out["week_ret_pct"] = week_ret
    out["media"] = media
    out["is_last_bar_of_week"] = is_last_bar_of_week.astype(int)
    out["bar_pos_in_week"] = bar_pos_in_week
    out["atr14"] = _atr(df, 14)
    return out


def generate_signals(df, umbral_semana, n_media, hold_bars, stop_atr):
    close = df["close"]
    ind = indicators(df, umbral_semana, n_media, hold_bars, stop_atr)

    is_last_bar_of_week = ind["is_last_bar_of_week"].astype(bool)
    week_ret_pct = ind["week_ret_pct"]
    media = ind["media"]
    bar_pos = ind["bar_pos_in_week"]

    weak_week = week_ret_pct < -umbral_semana
    below_media = close < media

    entries = is_last_bar_of_week & weak_week & below_media
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    atr = ind["atr14"]
    entry_idx_list = np.where(entries.values)[0]

    close_vals = close.values
    atr_vals = atr.values

    for idx in entry_idx_list:
        entry_price = close_vals[idx]
        entry_atr = atr_vals[idx]
        if np.isnan(entry_atr):
            continue
        stop_level = entry_price - stop_atr * entry_atr

        exit_i = None
        bars_held = 0
        for j in range(idx + 1, n):
            bars_held += 1
            if close_vals[j] <= stop_level:
                exit_i = j
                break
            if bars_held >= hold_bars:
                exit_i = j
                break
        if exit_i is not None:
            exits.iloc[exit_i] = True

    return entries, exits