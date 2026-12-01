import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (0, 4, "int"),
    "umbral_actividad": (0.3, 0.8, "float"),
    "hold_bars": (2, 10, "int"),
    "ret_objetivo": (0.0015, 0.008, "float"),
}


def indicators(df, hora_inicio, umbral_actividad, hold_bars, ret_objetivo):
    vol_media = df["volume"].rolling(window=120, min_periods=120).mean()
    ticks_rel = df["volume"] / vol_media
    ret = df["close"] / df["open"] - 1.0

    hora = pd.Series(df.index.hour, index=df.index)
    hora_fin = (hora_inicio + 3) % 24
    if hora_inicio <= hora_fin:
        en_ventana = (hora >= hora_inicio) & (hora <= hora_fin)
    else:
        en_ventana = (hora >= hora_inicio) | (hora <= hora_fin)

    out = pd.DataFrame(index=df.index)
    out["ticks_rel"] = ticks_rel
    out["ret"] = ret
    out["en_ventana"] = en_ventana.astype(float)
    return out


def generate_signals(df, hora_inicio, umbral_actividad, hold_bars, ret_objetivo):
    ind = indicators(df, hora_inicio, umbral_actividad, hold_bars, ret_objetivo)

    ticks_rel = ind["ticks_rel"]
    ret = ind["ret"]
    en_ventana = ind["en_ventana"] > 0.5

    cond_entrada = (
        en_ventana
        & (ticks_rel < umbral_actividad)
        & (ret < 0)
        & ticks_rel.notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(cond_entrada.to_numpy())
    close_vals = df["close"].to_numpy()

    occupied_until = -1
    for i in entry_idx:
        if i <= occupied_until:
            continue
        entries.iloc[i] = True
        entry_price = close_vals[i]
        objetivo = entry_price * (1.0 + ret_objetivo)

        max_hold_idx = min(i + hold_bars, n - 1)
        exit_idx = max_hold_idx
        for j in range(i + 1, max_hold_idx + 1):
            if close_vals[j] >= objetivo:
                exit_idx = j
                break
        exits.iloc[exit_idx] = True
        occupied_until = exit_idx

    return entries, exits