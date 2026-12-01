import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (10, 40, "int"),          # ventana para media de volumen y ATR
    "v_thr": (1.2, 4.0, "float"),  # umbral de volumen relativo (pico de actividad)
    "r_thr": (1.0, 3.0, "float"),  # umbral de rango relativo (vela larga)
    "t_mult": (0.5, 3.0, "float"), # objetivo de salida en múltiplos de ATR
    "max_hold": (3, 30, "int"),    # barras máximas en la operación
}


def indicators(df, n, v_thr, r_thr, t_mult, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # True range y ATR (solo usan datos hasta la barra actual)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=n, min_periods=n).mean()

    # Volumen relativo respecto a su propia media móvil
    vol_ma = volume.rolling(window=n, min_periods=n).mean()
    rel_vol = volume / vol_ma

    # Rango relativo respecto al ATR
    rel_range = (high - low) / atr

    bearish = close < open_

    # Barra de capitulación: bajista, con pico de volumen y de rango
    capitulation = (bearish & (rel_vol > v_thr) & (rel_range > r_thr)).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["rel_vol"] = rel_vol
    out["rel_range"] = rel_range
    out["bearish"] = bearish.astype(float)
    out["capitulation"] = capitulation.astype(float)
    return out


def generate_signals(df, n, v_thr, r_thr, t_mult, max_hold):
    ind = indicators(df, n, v_thr, r_thr, t_mult, max_hold)

    cap = ind["capitulation"].to_numpy().astype(bool)
    atr = ind["atr"].to_numpy()

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()

    n_bars = len(df)
    entries = np.zeros(n_bars, dtype=bool)
    exits = np.zeros(n_bars, dtype=bool)

    in_position = False
    target_level = 0.0
    stop_level = 0.0
    bars_held = 0

    prev_cap = False
    prev_high = np.nan
    prev_low = np.nan

    for i in range(n_bars):
        if in_position:
            bars_held += 1
            exit_now = False
            if close[i] >= target_level:
                exit_now = True
            elif close[i] < stop_level:
                exit_now = True
            elif bars_held >= max_hold:
                exit_now = True
            if exit_now:
                exits[i] = True
                in_position = False
        else:
            # Confirmación: la barra anterior fue capitulación bajista y el
            # precio actual ya cotiza por encima del máximo de esa barra.
            if i > 0 and prev_cap and not np.isnan(prev_high) and high[i] > prev_high:
                a = atr[i]
                if np.isnan(a):
                    a = 0.0
                entries[i] = True
                in_position = True
                target_level = close[i] + t_mult * a
                stop_level = prev_low  # mínimo de la barra de capitulación
                bars_held = 0

        prev_cap = bool(cap[i])
        prev_high = high[i]
        prev_low = low[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits