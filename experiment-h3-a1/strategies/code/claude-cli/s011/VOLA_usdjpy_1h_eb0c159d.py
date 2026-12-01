import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_period": (50, 150, "int"),      # ventana del ATR "verdadero" (spec: 100)
    "k": (1.5, 4.0, "float"),            # umbral de caida en multiplos de ATR (spec: 2.5)
    "vol_mult": (1.2, 3.5, "float"),     # umbral de volumen vs mediana 100 barras (spec: 2x)
    "close_pos_q": (0.10, 0.40, "float"),# cuartil inferior del rango de la barra (spec: 0.25)
    "hold_bars": (4, 16, "int"),         # horizonte temporal fijo de salida (spec: 8 barras)
}


def indicators(df, atr_period, k, vol_mult, close_pos_q, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # True range de la barra t (usa solo datos hasta el cierre de t: causal)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR "verdadero" de atr_period barras, evaluado AL CIERRE de t-1
    # (shift(1) excluye la barra actual, tal como pide el razonamiento).
    atr_raw = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr = atr_raw.shift(1)

    # Mediana de volumen de las atr_period barras PREVIAS (excluye la barra t)
    vol_median = volume.rolling(atr_period, min_periods=atr_period).median().shift(1)

    bar_range = (high - low)
    safe_range = bar_range.replace(0, np.nan)
    safe_atr = atr.replace(0, np.nan)
    safe_vol_median = vol_median.replace(0, np.nan)

    price_move = close - open_
    drop_atr = price_move / safe_atr  # caida en unidades de ATR (negativo = caida)
    close_pos = (close - low) / safe_range  # 0 = cerro en el low, 1 = cerro en el high
    vol_ratio = volume / safe_vol_median  # >1 => volumen por encima de la mediana

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "vol_median": vol_median,
            "bar_range": bar_range,
            "price_move": price_move,
            "drop_atr": drop_atr,
            "close_pos": close_pos,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, k, vol_mult, close_pos_q, hold_bars):
    ind = indicators(df, atr_period, k, vol_mult, close_pos_q, hold_bars)

    n = len(df)
    close = df["close"].to_numpy()
    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    atr = ind["atr"].to_numpy()
    drop_atr = ind["drop_atr"].to_numpy()
    close_pos = ind["close_pos"].to_numpy()
    vol_ratio = ind["vol_ratio"].to_numpy()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Condiciones de la "barra de panico" (comparaciones con NaN dan False de forma segura)
    cond_drop = drop_atr <= -k
    cond_close_pos = close_pos < close_pos_q
    cond_vol = vol_ratio > vol_mult
    raw_signal = cond_drop & cond_close_pos & cond_vol

    in_position = False
    entry_bar = -1
    entry_high = np.nan
    entry_stop = np.nan

    for t in range(n):
        if in_position:
            bars_held = t - entry_bar
            hit_target = close[t] > entry_high
            hit_stop = close[t] < entry_stop
            time_exit = bars_held >= hold_bars
            if hit_target or hit_stop or time_exit:
                exits.iloc[t] = True
                in_position = False
        else:
            valid_atr = not np.isnan(atr[t])
            if valid_atr and raw_signal[t]:
                entries.iloc[t] = True
                in_position = True
                entry_bar = t
                entry_high = high[t]
                entry_stop = low[t] - 0.5 * atr[t]

    return entries, exits