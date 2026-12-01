import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),      # ventana del ATR usado como referencia de volatilidad
    "k_atr": (0.5, 3.0, "float"),       # múltiplo del ATR que debe superar la caída acumulada de 3 barras
    "vol_mult": (0.5, 2.0, "float"),    # múltiplo de la media de volumen de 20 barras exigido en la 3ª barra
    "exit_frac": (0.2, 0.8, "float"),   # fracción del recorrido bajista de 3 barras que se debe recuperar para salir
    "max_hold": (5, 40, "int"),         # barras horarias máximas en posición antes de salida por tiempo
}


def indicators(df, atr_period, k_atr, vol_mult, exit_frac, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    down1 = close < close.shift(1)
    down2 = close.shift(1) < close.shift(2)
    down3 = close.shift(2) < close.shift(3)
    three_down = (down1 & down2 & down3).astype(float)

    # caída acumulada de las tres barras bajistas: desde el cierre 3 barras atrás hasta el cierre actual
    cum_drop = close.shift(3) - close
    drop_threshold = k_atr * atr

    vol_ma = volume.rolling(20, min_periods=20).mean()
    vol_ratio = volume / vol_ma

    # nivel de recuperación (target) y nivel de stop, calculados solo con datos hasta la barra actual
    retrace_level = close + exit_frac * (close.shift(3) - close)
    stop_level = low - 0.5 * atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "three_down": three_down,
            "cum_drop": cum_drop,
            "drop_threshold": drop_threshold,
            "vol_ratio": vol_ratio,
            "retrace_level": retrace_level,
            "stop_level": stop_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, k_atr, vol_mult, exit_frac, max_hold):
    ind = indicators(df, atr_period, k_atr, vol_mult, exit_frac, max_hold)
    n = len(df)

    high = df["high"].to_numpy(copy=True)
    low = df["low"].to_numpy(copy=True)

    three_down = ind["three_down"].to_numpy(copy=True)
    cum_drop = ind["cum_drop"].to_numpy(copy=True)
    drop_threshold = ind["drop_threshold"].to_numpy(copy=True)
    vol_ratio = ind["vol_ratio"].to_numpy(copy=True)
    retrace_level = ind["retrace_level"].to_numpy(copy=True)
    stop_level = ind["stop_level"].to_numpy(copy=True)

    raw_signal = np.zeros(n, dtype=bool)
    for t in range(n):
        if three_down[t] == 1.0:
            cd = cum_drop[t]
            th = drop_threshold[t]
            vr = vol_ratio[t]
            if not (np.isnan(cd) or np.isnan(th) or np.isnan(vr)):
                if cd > th and vr > vol_mult:
                    raw_signal[t] = True

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_bar = -1
    target_price = np.nan
    stop_price = np.nan

    for t in range(n):
        if not in_position:
            if t > 0 and raw_signal[t - 1]:
                tgt = retrace_level[t - 1]
                stp = stop_level[t - 1]
                if not (np.isnan(tgt) or np.isnan(stp)):
                    entries[t] = True
                    in_position = True
                    entry_bar = t
                    target_price = tgt
                    stop_price = stp
        else:
            bars_held = t - entry_bar
            hit_target = high[t] >= target_price
            hit_stop = low[t] <= stop_price
            hit_time = bars_held >= max_hold
            if hit_target or hit_stop or hit_time:
                exits[t] = True
                in_position = False
                target_price = np.nan
                stop_price = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s