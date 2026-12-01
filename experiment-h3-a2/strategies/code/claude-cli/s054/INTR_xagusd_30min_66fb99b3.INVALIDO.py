import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "ret_thr": (0.5, 3.0, "float"),
    "vol_ratio": (0.3, 0.9, "float"),
    "hold_max": (4, 48, "int"),
}


def indicators(df, atr_n, ret_thr, vol_ratio, hold_max):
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

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    ret = close.diff()
    vol_mean = volume.rolling(atr_n, min_periods=atr_n).mean()
    vol_frac = volume / vol_mean
    drop_score = ret / atr
    # cierre dos barras atras: sirve para reconstruir, en la barra de entrada
    # (t+1), el cierre previo a la barra de caida (t-1).
    ref_close = close.shift(2)

    out = pd.DataFrame(
        {
            "atr": atr,
            "ret": ret,
            "vol_mean": vol_mean,
            "vol_frac": vol_frac,
            "drop_score": drop_score,
            "ref_close": ref_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, ret_thr, vol_ratio, hold_max):
    ind = indicators(df, atr_n, ret_thr, vol_ratio, hold_max)
    atr = ind["atr"]
    ret = ind["ret"]
    vol_mean = ind["vol_mean"]
    volume = df["volume"]

    # Barra cerrada t: desplome (ret muy negativo respecto al ATR) ocurrido
    # con actividad baja (volumen inferior a vol_ratio * media de volumen).
    cond_ret = ret < (-ret_thr * atr)
    cond_vol = volume < (vol_ratio * vol_mean)
    cond_drop = (cond_ret & cond_vol).fillna(False)

    # La entrada candidata se ejecuta en la apertura de la barra siguiente (t+1).
    signal = cond_drop.shift(1).fillna(False)
    # ATR de la barra de caida (t), alineado a la barra de entrada (t+1).
    atr_at_signal = atr.shift(1)
    # Cierre previo a la barra de caida (close en t-1), ya alineado a t+1
    # porque ref_close en indicators() es close.shift(2).
    ref_close_at_entry = ind["ref_close"]

    n = len(df)
    close_vals = df["close"].to_numpy()
    open_vals = df["open"].to_numpy()
    signal_vals = signal.to_numpy()
    ref_vals = ref_close_at_entry.to_numpy()
    atr_vals = atr_at_signal.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    ref_close = np.nan
    atr_entry = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            c = close_vals[i]
            if math.isnan(c):
                continue
            stop_level = entry_price - ret_thr * atr_entry
            recovered = c >= ref_close
            timed_out = bars_held >= hold_max
            stopped = c <= stop_level
            if recovered or timed_out or stopped:
                exits_out[i] = True
                in_position = False
        else:
            if signal_vals[i]:
                rc = ref_vals[i]
                ae = atr_vals[i]
                op = open_vals[i]
                if not (math.isnan(rc) or math.isnan(ae) or math.isnan(op)):
                    in_position = True
                    entry_price = op
                    ref_close = rc
                    atr_entry = ae
                    bars_held = 0
                    entries_out[i] = True

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)
    return entries, exits