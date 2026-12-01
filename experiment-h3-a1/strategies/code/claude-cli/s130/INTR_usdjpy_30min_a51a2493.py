import pandas as pd

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "k": (1.0, 3.5, "float"),
    "impulso_n": (3, 20, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, ma_n, k, impulso_n, hold_max):
    close = df["close"]

    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    std = close.rolling(window=ma_n, min_periods=ma_n).std()
    banda_inferior = sma - k * std
    retorno_impulso = close / close.shift(impulso_n) - 1.0

    return pd.DataFrame(
        {
            "sma": sma,
            "std": std,
            "banda_inferior": banda_inferior,
            "retorno_impulso": retorno_impulso,
        },
        index=df.index,
    )


def generate_signals(df, ma_n, k, impulso_n, hold_max):
    close = df["close"]

    sma = close.rolling(window=ma_n, min_periods=ma_n).mean()
    std = close.rolling(window=ma_n, min_periods=ma_n).std()
    banda_inferior = sma - k * std
    retorno_impulso = close / close.shift(impulso_n) - 1.0

    # Condición de entrada "cruda": sobreextensión bajo la banda inferior
    # con impulso negativo previo (extensión en curso, no ruido puntual).
    raw_entry = (close < banda_inferior) & (retorno_impulso < 0.0)
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_since_entry = 0

    close_vals = close.values
    sma_vals = sma.values
    raw_entry_vals = raw_entry.values
    n = len(df)

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            price_i = close_vals[i]
            sma_i = sma_vals[i]

            reverted = pd.notna(sma_i) and price_i > sma_i
            timed_out = bars_since_entry >= hold_max

            if reverted or timed_out:
                exits.iloc[i] = True
                in_position = False

    return entries, exits