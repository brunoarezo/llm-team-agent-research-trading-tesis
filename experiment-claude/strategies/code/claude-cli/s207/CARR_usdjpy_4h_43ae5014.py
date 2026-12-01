import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_break": (5, 30, "int"),
    "n_estructura": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "retroceso_atr": (1.0, 5.0, "float"),
}


def indicators(df, n_break, n_estructura, atr_n, retroceso_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Nivel de ruptura: máximo de las n_break barras PREVIAS (excluye la barra actual)
    breakout_level = high.rolling(n_break).max().shift(1)

    # Estructura de mínimos: ventana actual (barras ya cerradas) vs. ventana previa no solapada
    low_min_now = low.rolling(n_estructura).min()
    low_min_prev = low_min_now.shift(n_estructura)

    # ATR causal (True Range con cierre previo)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["breakout_level"] = breakout_level
    out["low_min_now"] = low_min_now
    out["low_min_prev"] = low_min_prev
    out["atr"] = atr
    out["higher_lows"] = (low_min_now > low_min_prev).astype(float)
    out["breakout_signal"] = (close > breakout_level).astype(float)
    return out


def generate_signals(df, n_break, n_estructura, atr_n, retroceso_atr):
    ind = indicators(df, n_break, n_estructura, atr_n, retroceso_atr)
    close = df["close"]
    n = len(df)

    breakout_level = ind["breakout_level"]
    low_min_now = ind["low_min_now"]
    low_min_prev = ind["low_min_prev"]
    atr = ind["atr"]

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    running_max = -np.inf

    for i in range(n):
        c = close.iloc[i]

        if not in_position:
            bl = breakout_level.iloc[i]
            lmn = low_min_now.iloc[i]
            lmp = low_min_prev.iloc[i]
            valid = not (pd.isna(bl) or pd.isna(lmn) or pd.isna(lmp))
            if valid and c > bl and lmn > lmp:
                entries.iloc[i] = True
                in_position = True
                running_max = c
        else:
            running_max = max(running_max, c)

            lmn = low_min_now.iloc[i]
            structure_break = (not pd.isna(lmn)) and c < lmn

            atr_val = atr.iloc[i]
            drawdown_exit = (not pd.isna(atr_val)) and (running_max - c) > retroceso_atr * atr_val

            if structure_break or drawdown_exit:
                exits.iloc[i] = True
                in_position = False
                running_max = -np.inf

    return entries, exits