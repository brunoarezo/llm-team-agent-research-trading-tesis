import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (5, 12, "int"),
    "umbral_ret": (5.0, 60.0, "float"),
    "hold_bars": (2, 14, "int"),
}


def _asian_close_return_bps(df, hora_entrada):
    # Retorno acumulado desde el cierre de Nueva York (proxy: barra de hora 21 UTC)
    # hasta la hora de entrada, usando solo barras ya cerradas.
    hours = df.index.hour
    ny_close_mask = hours == 21

    ny_close_close = pd.Series(np.where(ny_close_mask, df["close"], np.nan), index=df.index)
    ny_close_close = ny_close_close.ffill()
    # Se referencia al cierre de NY previo (ya conocido, sin usar datos futuros)
    ny_close_close_prev = ny_close_close.shift(1)

    ret_bps = (df["close"] - ny_close_close_prev) / ny_close_close_prev * 10000.0

    entry_hour_mask = hours == hora_entrada
    ret_at_entry = pd.Series(np.where(entry_hour_mask, ret_bps, np.nan), index=df.index)
    return ret_at_entry, entry_hour_mask


def indicators(df, hora_entrada, umbral_ret, hold_bars):
    ret_at_entry, entry_hour_mask = _asian_close_return_bps(df, hora_entrada)

    out = pd.DataFrame(index=df.index)
    out["ret_asia_bps"] = ret_at_entry
    out["entry_hour_mask"] = entry_hour_mask
    out["umbral_ret"] = umbral_ret
    out["hold_bars"] = hold_bars
    return out


def generate_signals(df, hora_entrada, umbral_ret, hold_bars):
    ret_at_entry, entry_hour_mask = _asian_close_return_bps(df, hora_entrada)

    entries = (entry_hour_mask & (ret_at_entry < -umbral_ret)).fillna(False)
    entries = entries.astype(bool)

    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits