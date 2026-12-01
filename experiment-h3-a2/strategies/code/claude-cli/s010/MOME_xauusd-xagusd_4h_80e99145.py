import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 120, "int"),
    "mom_len": (3, 60, "int"),
}


def indicators(df_a, df_b, ma_len, mom_len):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = np.log(close_a) - np.log(close_b)
    spread_ma = spread.rolling(window=ma_len, min_periods=ma_len).mean()
    momentum = spread.diff(mom_len)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_ma"] = spread_ma
    out["momentum"] = momentum
    out["above_ma"] = spread > spread_ma
    out["below_ma"] = spread < spread_ma
    out["mom_pos"] = momentum > 0
    out["mom_neg"] = momentum < 0

    return out


def generate_signals(df_a, df_b, ma_len, mom_len):
    ind = indicators(df_a, df_b, ma_len, mom_len)

    above_ma = ind["above_ma"]
    below_ma = ind["below_ma"]
    mom_pos = ind["mom_pos"]
    mom_neg = ind["mom_neg"]

    valid = ind["spread_ma"].notna() & ind["momentum"].notna()

    long_condition = (above_ma & mom_pos) & valid
    short_condition = (below_ma & mom_neg) & valid

    entries_long = long_condition & (~long_condition.shift(1, fill_value=False))
    entries_short = short_condition & (~short_condition.shift(1, fill_value=False))

    # Salida de largo: el spread cruza la media hacia abajo, o el momentum deja de ser positivo
    exits_long = (below_ma | mom_neg) & valid

    # Salida de corto: el spread cruza la media hacia arriba, o el momentum deja de ser negativo
    exits_short = (above_ma | mom_pos) & valid

    entries_long = entries_long.fillna(False)
    exits_long = exits_long.fillna(False)
    entries_short = entries_short.fillna(False)
    exits_short = exits_short.fillna(False)

    # Garantizar exclusividad estricta entre entradas largo/corto en la misma barra
    conflict = entries_long & entries_short
    entries_long = entries_long & ~conflict
    entries_short = entries_short & ~conflict

    return entries_long, exits_long, entries_short, exits_short