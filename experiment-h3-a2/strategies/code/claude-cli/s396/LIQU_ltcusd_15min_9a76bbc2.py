import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_caida": (1.5, 5.0, "float"),
    "ventana_vol": (24, 240, "int"),
    "hold_bars": (2, 24, "int"),
}


def indicators(df, umbral_caida, ventana_vol, hold_bars):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()
    vol_ret = ret.rolling(ventana_vol, min_periods=ventana_vol).std()

    # umbral de caída en términos de retorno (negativo)
    caida_umbral_ret = -umbral_caida * vol_ret

    # mediana de volumen de tics (actividad) en la misma ventana
    mediana_vol = volume.rolling(ventana_vol, min_periods=ventana_vol).median()

    # rango de la barra y punto medio
    rango = high - low
    punto_medio = low + rango / 2.0

    # posición del cierre dentro del rango (0 = en el mínimo, 1 = en el máximo)
    pos_cierre_en_rango = (close - low) / rango.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_ret"] = vol_ret
    out["caida_umbral_ret"] = caida_umbral_ret
    out["mediana_vol"] = mediana_vol
    out["rango"] = rango
    out["punto_medio"] = punto_medio
    out["pos_cierre_en_rango"] = pos_cierre_en_rango
    return out


def generate_signals(df, umbral_caida, ventana_vol, hold_bars):
    close = df["close"]
    ind = indicators(df, umbral_caida, ventana_vol, hold_bars)

    ret_prev = ind["ret"].shift(1)
    caida_umbral_ret_prev = ind["caida_umbral_ret"].shift(1)
    volume_prev = df["volume"].shift(1)
    mediana_vol_prev = ind["mediana_vol"].shift(1)
    pos_cierre_en_rango_prev = ind["pos_cierre_en_rango"].shift(1)
    punto_medio_prev = ind["punto_medio"].shift(1)

    cond_caida = ret_prev < caida_umbral_ret_prev
    cond_tics_bajos = volume_prev < mediana_vol_prev
    cond_no_extremo = pos_cierre_en_rango_prev > 0.0

    entries = cond_caida & cond_tics_bajos & cond_no_extremo
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    n = len(df)
    exit_mask = np.zeros(n, dtype=bool)
    close_vals = close.values
    punto_medio_prev_vals = punto_medio_prev.values

    for i in entry_idx:
        limite = min(i + hold_bars, n - 1)
        salida_hecha = False
        for j in range(i + 1, limite + 1):
            objetivo = punto_medio_prev_vals[i]
            if not np.isnan(objetivo) and close_vals[j] >= objetivo:
                exit_mask[j] = True
                salida_hecha = True
                break
        if not salida_hecha and limite > i:
            exit_mask[limite] = True

    exits = pd.Series(exit_mask, index=df.index)

    return entries, exits