import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_cierre": (16, 23, "int"),
    "hora_reapertura": (10, 20, "int"),
    "filtro_participacion": (0.5, 1.3, "float"),
    "n_tendencia": (50, 400, "int"),
    "hold_max": (8, 40, "int"),
}


def indicators(df, hora_cierre, hora_reapertura, filtro_participacion, n_tendencia, hold_max):
    n_vol = 20  # ventana fija de comparación de volumen por hora (no es parámetro libre)

    hour = pd.Series(df.index.hour, index=df.index)

    # Media histórica del volumen de la barra de cierre, calculada solo con
    # barras previas de la MISMA hora (excluye la barra actual vía shift(1)).
    mask_cierre = hour == hora_cierre
    vol_en_hora = df["volume"].where(mask_cierre)
    vol_en_hora_valida = vol_en_hora.dropna()
    vol_media_hist = (
        vol_en_hora_valida.rolling(window=n_vol, min_periods=n_vol).mean().shift(1)
    )
    vol_media_hora = vol_media_hist.reindex(df.index)

    ratio_volumen = df["volume"] / vol_media_hora

    # Tendencia de largo plazo (solo con datos hasta la barra actual, incluida).
    sma_tendencia = df["close"].rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["mask_cierre"] = mask_cierre.astype(float)
    out["mask_reapertura"] = (hour == hora_reapertura).astype(float)
    out["vol_media_hora"] = vol_media_hora
    out["ratio_volumen"] = ratio_volumen
    out["sma_tendencia"] = sma_tendencia
    return out


def generate_signals(df, hora_cierre, hora_reapertura, filtro_participacion, n_tendencia, hold_max):
    ind = indicators(df, hora_cierre, hora_reapertura, filtro_participacion, n_tendencia, hold_max)

    n = len(df)
    hours = np.asarray(df.index.hour)

    cond_hora = ind["mask_cierre"] > 0.5
    cond_vol = df["volume"] <= (filtro_participacion * ind["vol_media_hora"])
    cond_tendencia = df["close"] > ind["sma_tendencia"]

    cond_vol = cond_vol.fillna(False)
    cond_tendencia = cond_tendencia.fillna(False)

    entries_bool = (cond_hora & cond_vol & cond_tendencia).fillna(False)
    entries_arr = entries_bool.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    entry_positions = np.where(entries_arr)[0]
    last_idx = n - 1

    for i in entry_positions:
        limite = min(i + hold_max, last_idx)
        salida_pos = None
        j = i + 1
        tope = min(i + hold_max, last_idx)
        while j <= tope:
            if hours[j] == hora_reapertura:
                salida_pos = j
                break
            j += 1
        if salida_pos is None:
            salida_pos = limite
        exits_arr[salida_pos] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits