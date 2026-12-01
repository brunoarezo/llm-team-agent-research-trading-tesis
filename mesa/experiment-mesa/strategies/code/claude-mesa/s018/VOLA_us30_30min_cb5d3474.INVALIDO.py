import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_lo": (0.3, 1.5, "float"),
    "k_hi": (1.5, 4.0, "float"),
    "hold_max": (4, 40, "int"),
    "stop_atr": (1.0, 5.0, "float"),
}


def indicators(df, k_lo, k_hi, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))
    ret2 = log_ret ** 2

    # Varianzas medidas en ventanas multiplo de un dia entero (48 y 480 barras
    # de 30min), sobre TODAS las barras (incluida la de las 00:00), sin usar
    # informacion futura: ventanas puramente causales.
    var_short = ret2.rolling(48, min_periods=48).mean()
    var_long = ret2.rolling(480, min_periods=480).mean()

    r = var_short / var_long
    r = r.replace([np.inf, -np.inf], np.nan)

    # ATR(48) causal, medido con la info disponible hasta la barra actual.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr48 = tr.rolling(48, min_periods=48).mean()

    # Cruce de r por debajo de k_lo viniendo de arriba (usa solo t-1 y t).
    r_prev = r.shift(1)
    cross_down = (r_prev >= k_lo) & (r < k_lo)

    # Hubo tormenta (r >= k_hi) en alguna de las 96 barras ANTERIORES a t
    # (es decir, entre t-96 y t-1): se calcula sobre r desplazada una barra
    # para no mirar el valor de r en la propia barra t.
    storm_prev = r_prev.rolling(96, min_periods=1).max() >= k_hi

    hour = pd.Series(df.index.hour, index=df.index)
    hour_ok = (hour >= 14) & (hour <= 22)

    out = pd.DataFrame(
        {
            "var_short": var_short,
            "var_long": var_long,
            "r": r,
            "atr48": atr48,
            "cross_down": cross_down.fillna(False),
            "storm_prev": storm_prev.fillna(False),
            "hour_ok": hour_ok,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_lo, k_hi, hold_max, stop_atr):
    ind = indicators(df, k_lo, k_hi, hold_max, stop_atr)

    raw_signal = (ind["cross_down"] & ind["storm_prev"] & ind["hour_ok"]).fillna(False).to_numpy()
    close = df["close"].to_numpy()
    atr48 = ind["atr48"].to_numpy()
    hours = df.index.hour.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    refractory = 192
    hold_max_i = int(hold_max)

    in_position = False
    pending_exit = False
    entry_pos = -10 ** 9
    last_entry_pos = -10 ** 9
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            if pending_exit:
                exits[i] = True
                in_position = False
                pending_exit = False
                continue

            bars_held = i - entry_pos
            stop_price = entry_price - stop_atr * entry_atr
            exit_cond = (bars_held >= hold_max_i) or (
                not np.isnan(stop_price) and close[i] < stop_price
            )

            if exit_cond:
                if hours[i] == 0 and i < n - 1:
                    pending_exit = True
                else:
                    exits[i] = True
                    in_position = False
        else:
            if raw_signal[i] and (i - last_entry_pos) >= refractory:
                if not np.isnan(atr48[i]):
                    entries[i] = True
                    in_position = True
                    entry_pos = i
                    last_entry_pos = i
                    entry_price = close[i]
                    entry_atr = atr48[i]

    # Si queda una posicion abierta al final de la serie, se fuerza el cierre
    # en la ultima barra disponible para no dejar operaciones sin salida.
    if in_position:
        exits[n - 1] = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s