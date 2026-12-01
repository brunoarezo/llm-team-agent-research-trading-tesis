import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_dias": (10, 60, "int"),
    "ratio_rango": (1.2, 4.0, "float"),
    "cierre_bajo": (0.1, 0.5, "float"),
    "hold_bars": (2, 20, "int"),
    "tp_atr": (0.3, 3.0, "float"),
}

# Stop fijo (mas ancho que el objetivo variable tp_atr), no es parametro libre
# porque no cambia la naturaleza de la senal, solo su gestion de riesgo interna.
_STOP_ATR_MULT = 3.0


def indicators(df, ventana_dias, ratio_rango, cierre_bajo, hold_bars, tp_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rng = high - low
    rng_safe = rng.replace(0.0, np.nan)

    # r_t: rango realizado relativo al cierre de la barra
    r = rng / close
    # pos_t: posicion del cierre dentro del rango de la barra
    pos = (close - low) / rng_safe

    # Mediana de r por hora del dia, usando SOLO barras anteriores a t
    # (shift(1) antes del rolling evita cualquier fuga de informacion de t).
    time_key = pd.Series(df.index.strftime("%H:%M"), index=df.index)
    m = (
        r.groupby(time_key, group_keys=False)
        .apply(lambda s: s.shift(1).rolling(window=ventana_dias, min_periods=ventana_dias).median())
        .reindex(df.index)
    )

    ratio = (r / m).replace([np.inf, -np.inf], np.nan)

    # ATR(14) causal (Wilder simplificado con media movil simple de TR)
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    bearish_close = (close < open_).astype(float)

    out = pd.DataFrame(
        {
            "range_pct": r,
            "median_range_pct_same_hour": m,
            "range_ratio": ratio,
            "close_pos_in_range": pos,
            "atr14": atr14,
            "bearish_close": bearish_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ventana_dias, ratio_rango, cierre_bajo, hold_bars, tp_atr):
    ind = indicators(df, ventana_dias, ratio_rango, cierre_bajo, hold_bars, tp_atr)

    open_ = df["open"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    ratio = ind["range_ratio"].to_numpy(dtype=float)
    pos = ind["close_pos_in_range"].to_numpy(dtype=float)
    bearish = ind["bearish_close"].to_numpy(dtype=float)
    atr14 = ind["atr14"].to_numpy(dtype=float)

    n = len(df)

    # Condicion evaluada al cierre de la barra t (informacion ya conocida)
    valid = ~(np.isnan(ratio) | np.isnan(pos) | np.isnan(atr14))
    raw_signal = np.zeros(n, dtype=bool)
    raw_signal[valid] = (
        (ratio[valid] >= ratio_rango)
        & (pos[valid] <= cierre_bajo)
        & (bearish[valid] >= 0.5)
        & (atr14[valid] > 0)
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    atr_at_entry = np.nan
    entry_index = -1

    for i in range(1, n):
        if not in_position:
            # senal generada al cierre de la barra i-1 -> entrada en apertura de i
            if raw_signal[i - 1]:
                in_position = True
                entries[i] = True
                entry_price = open_[i]
                atr_at_entry = atr14[i - 1]
                entry_index = i
        else:
            if entry_price > 0 and not math.isnan(atr_at_entry):
                current_ret = (close[i] - entry_price) / entry_price
                tp_level = tp_atr * atr_at_entry / entry_price
                stop_level = -_STOP_ATR_MULT * atr_at_entry / entry_price
            else:
                current_ret, tp_level, stop_level = 0.0, np.inf, -np.inf

            bars_since_entry = i - entry_index
            # salida por tiempo: cierre de la barra t+hold_bars (t = entry_index - 1)
            time_exit = bars_since_entry >= (hold_bars - 1)

            if current_ret >= tp_level or current_ret <= stop_level or time_exit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                atr_at_entry = np.nan
                entry_index = -1

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)

    return entries, exits