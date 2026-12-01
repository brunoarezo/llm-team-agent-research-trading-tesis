import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 20, "int"),   # hora (en el índice del dataframe) que aproxima el cierre de Londres
    "tick_ratio": (0.2, 0.9, "float"), # umbral de actividad retirada: volumen actual < tick_ratio * media histórica
    "tick_n": (10, 60, "int"),         # nº de días previos (misma hora) usados para la media de referencia
    "hold_bars": (4, 20, "int"),       # barras de 1h que se mantiene la posición tras la entrada
}


def indicators(df, hora_entrada, tick_ratio, tick_n, hold_bars):
    idx = df.index
    is_entry_hour = idx.hour == hora_entrada

    # Volumen (proxy de tics) solo en las barras de la hora objetivo, en orden temporal.
    vol_en_hora = df.loc[is_entry_hour, "volume"]

    # Media de las tick_n barras PREVIAS de esa misma hora (shift(1) excluye la barra actual,
    # rolling mira solo hacia atrás -> sin fuga de información futura).
    avg_prev = vol_en_hora.shift(1).rolling(tick_n, min_periods=tick_n).mean()

    avg_vol_hora = pd.Series(np.nan, index=idx)
    avg_vol_hora.loc[is_entry_hour] = avg_prev

    vol_ratio = df["volume"] / avg_vol_hora

    out = pd.DataFrame(index=idx)
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["avg_vol_hora"] = avg_vol_hora
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, hora_entrada, tick_ratio, tick_n, hold_bars):
    ind = indicators(df, hora_entrada, tick_ratio, tick_n, hold_bars)

    entry_hour_mask = ind["is_entry_hour"] > 0.5
    has_history = ind["avg_vol_hora"].notna()
    actividad_retirada = df["volume"] < (tick_ratio * ind["avg_vol_hora"])

    entries = entry_hour_mask & has_history & actividad_retirada
    entries = entries.fillna(False).astype(bool)

    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits