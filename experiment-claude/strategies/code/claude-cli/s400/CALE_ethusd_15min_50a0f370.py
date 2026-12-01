import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (3, 5, "int"),
    "hora_entrada": (0, 23, "int"),
    "ventana_vol": (24, 240, "int"),
    "hold_bars": (24, 240, "int"),
}


def indicators(df, dia_entrada, hora_entrada, ventana_vol, hold_bars):
    close = df["close"]

    ret = close.pct_change()
    # volatilidad realizada sobre ventana_vol barras cerradas, excluyendo la barra actual
    realized_vol = ret.rolling(ventana_vol).std().shift(1)
    vol_median = realized_vol.rolling(ventana_vol).median()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["dow"] = dow
    out["hour"] = hour
    out["calm_market"] = (realized_vol < vol_median).astype(float)
    return out


def generate_signals(df, dia_entrada, hora_entrada, ventana_vol, hold_bars):
    ind = indicators(df, dia_entrada, hora_entrada, ventana_vol, hold_bars)

    is_entry_bar = (ind["dow"] == dia_entrada) & (ind["hour"] == hora_entrada)
    calm = ind["calm_market"].fillna(0).astype(bool)

    entries = is_entry_bar & calm
    entries = entries.fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=df.index)
    exit_positions = entry_idx + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    if len(exit_positions) > 0:
        exits.iloc[exit_positions] = True

    return entries, exits