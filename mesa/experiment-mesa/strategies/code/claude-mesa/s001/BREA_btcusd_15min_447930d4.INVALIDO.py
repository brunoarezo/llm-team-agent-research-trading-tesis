import pandas as pd
import numpy as np

PARAM_SPACE = {
    "don_len": (336, 4200, "int"),
    "trail_atr": (6.0, 24.0, "float"),
}


def indicators(df, don_len, trail_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Nivel estructural: maximo de las don_len barras PREVIAS a la actual
    # (rolling incluye la barra actual, por eso se desplaza 1 para excluirla).
    donchian_high = high.rolling(window=don_len, min_periods=don_len).max().shift(1)

    # True range clasico usando el cierre previo (sin fuga de informacion).
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    # ATR(96) sobre las 96 barras cerradas ANTERIORES: se desplaza 1 para
    # que en la barra t solo se use informacion hasta t-1.
    atr = true_range.rolling(window=96, min_periods=96).mean().shift(1)

    out = pd.DataFrame(
        {
            "donchian_high": donchian_high,
            "true_range": true_range,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, don_len, trail_atr):
    ind = indicators(df, don_len, trail_atr)
    donchian_high = ind["donchian_high"].to_numpy()
    atr = ind["atr"].to_numpy()
    close = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    refractory = 480
    in_position = False
    last_entry_idx = -(refractory + 1)
    max_close = -np.inf

    for i in range(n):
        if in_position:
            if close[i] > max_close:
                max_close = close[i]
            a = atr[i]
            if not np.isnan(a):
                threshold = max_close - trail_atr * a
                if close[i] <= threshold:
                    exits[i] = True
                    in_position = False
                    max_close = -np.inf
        else:
            level = donchian_high[i]
            if not np.isnan(level) and close[i] > level:
                if (i - last_entry_idx) > refractory:
                    entries[i] = True
                    in_position = True
                    last_entry_idx = i
                    max_close = close[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits