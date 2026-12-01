import pandas as pd

PARAM_SPACE = {
    "n_struct": (5, 40, "int"),
    "n_slow": (20, 100, "int"),
}


def indicators(df, n_struct, n_slow):
    n_struct = int(n_struct)
    n_slow = int(n_slow)

    low = df["low"]
    close = df["close"]

    # Mínimo más bajo de las n_struct barras ANTERIORES a la barra actual
    # (el shift(1) excluye la barra en curso, evitando cualquier dato futuro).
    structure_low = low.shift(1).rolling(window=n_struct, min_periods=n_struct).min()

    # Media móvil simple de n_slow barras usando el cierre ya conocido.
    sma_slow = close.rolling(window=n_slow, min_periods=n_slow).mean()

    out = pd.DataFrame(index=df.index)
    out["low"] = low
    out["close"] = close
    out["structure_low"] = structure_low
    out["sma_slow"] = sma_slow
    out["higher_low_margin"] = low - structure_low
    out["dist_to_sma"] = close - sma_slow
    return out


def generate_signals(df, n_struct, n_slow):
    ind = indicators(df, n_struct, n_slow)

    higher_low = ind["low"] > ind["structure_low"]
    above_sma = ind["close"] > ind["sma_slow"]
    entries = (higher_low & above_sma).fillna(False).astype(bool)

    structure_break = ind["close"] < ind["structure_low"]
    below_sma = ind["close"] < ind["sma_slow"]
    exits = (structure_break | below_sma).fillna(False).astype(bool)

    return entries, exits