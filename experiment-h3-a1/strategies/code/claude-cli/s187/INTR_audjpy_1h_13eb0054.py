import pandas as pd

PARAM_SPACE = {
    "hora_entrada": (21, 27, "int"),     # hora UTC objetivo (mod 24); 24 -> 00:00 UTC ~ apertura Tokio
    "sma_largo": (100, 300, "int"),      # SMA larga de carry (régimen)
    "atr_n": (7, 28, "int"),             # periodo ATR
    "max_atr_mult": (1.2, 3.0, "float"), # tope de ATR vs su mediana reciente
    "hold_bars": (3, 12, "int"),         # duración del hold en barras 1h
}


def indicators(df, hora_entrada, sma_largo, atr_n, max_atr_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    sma_carry = close.rolling(sma_largo, min_periods=sma_largo).mean()
    atr_median = atr.rolling(sma_largo, min_periods=sma_largo).median()
    hour_of_day = pd.Series(df.index.hour, index=df.index).astype(float)

    out = pd.DataFrame(
        {
            "sma_carry": sma_carry,
            "atr": atr,
            "atr_median": atr_median,
            "close_minus_sma": close - sma_carry,
            "hour_of_day": hour_of_day,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, sma_largo, atr_n, max_atr_mult, hold_bars):
    ind = indicators(df, hora_entrada, sma_largo, atr_n, max_atr_mult, hold_bars)

    target_hour = hora_entrada % 24
    hour_match = ind["hour_of_day"] == float(target_hour)

    # Usar solo la última barra CERRADA antes de la apertura de la barra de entrada
    close_prev = df["close"].shift(1)
    sma_prev = ind["sma_carry"].shift(1)
    atr_prev = ind["atr"].shift(1)
    atr_median_prev = ind["atr_median"].shift(1)

    regimen_carry_ok = close_prev > sma_prev
    estabilidad_ok = atr_prev <= (max_atr_mult * atr_median_prev)

    entries = hour_match & regimen_carry_ok & estabilidad_ok
    entries = entries.fillna(False).astype(bool)

    exits = entries.shift(hold_bars)
    exits = exits.fillna(False).astype(bool)

    return entries, exits