import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (16, 20, "int"),
    "hora_salida": (2, 6, "int"),
    "n_vol": (10, 40, "int"),
    "vol_mult": (1.5, 4.0, "float"),
}


def indicators(df, hora_entrada, hora_salida, n_vol, vol_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    n_vol_int = int(round(n_vol))
    atr = true_range.rolling(window=n_vol_int, min_periods=n_vol_int).mean()

    hour = df.index.hour
    hora_entrada_i = int(round(hora_entrada))
    hora_salida_i = int(round(hora_salida))

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["vol_ratio"] = true_range / atr
    out["is_entry_hour"] = (hour == hora_entrada_i).astype(int)
    out["is_exit_hour"] = (hour == hora_salida_i).astype(int)
    return out


def generate_signals(df, hora_entrada, hora_salida, n_vol, vol_mult):
    ind = indicators(df, hora_entrada, hora_salida, n_vol, vol_mult)

    is_entry_hour = ind["is_entry_hour"] == 1
    is_exit_hour = ind["is_exit_hour"] == 1

    # Filtro de cola: no entrar si el TR de la última barra cerrada
    # supera vol_mult veces el ATR de n_vol barras (evita inventario
    # en medio de un desplazamiento en curso).
    vol_ok = ind["vol_ratio"] <= vol_mult
    vol_ok = vol_ok.fillna(False)

    entries = is_entry_hour & vol_ok
    exits = is_exit_hour

    entries = entries.reindex(df.index, fill_value=False).astype(bool)
    exits = exits.reindex(df.index, fill_value=False).astype(bool)

    return entries, exits