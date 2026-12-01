import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ventana": (18, 4, "int"),
    "pct_tics": (10, 50, "float"),
    "k_desplaz": (0.3, 2.5, "float"),
    "vol_lookback": (30, 150, "int"),
    "hold_bars": (1, 6, "int"),
}


def _en_ventana(hour_series, hora_ventana, duracion=3):
    # Genera las horas de la ventana (hora_ventana, hora_ventana+1, hora_ventana+2),
    # con wrap-around módulo 24 para cubrir el cruce de medianoche.
    horas_ventana = [(hora_ventana + i) % 24 for i in range(duracion)]
    return hour_series.isin(horas_ventana)


def indicators(df, hora_ventana, pct_tics, k_desplaz, vol_lookback, hold_bars):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()

    # Percentil rolling del volumen de tics sobre las últimas 200 barras (solo pasado)
    vol_pct_rank = volume.rolling(200, min_periods=20).apply(
        lambda x: (x <= x.iloc[-1]).mean() * 100.0, raw=False
    )

    # Desviación típica de retornos sobre vol_lookback barras (solo pasado)
    ret_std = ret.rolling(vol_lookback, min_periods=max(5, vol_lookback // 2)).std()

    desplazamiento_umbral = -k_desplaz * ret_std

    horas = df.index.hour
    en_ventana = _en_ventana(pd.Series(horas, index=df.index), hora_ventana, duracion=3)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_pct_rank"] = vol_pct_rank
    out["ret_std"] = ret_std
    out["desplazamiento_umbral"] = desplazamiento_umbral
    out["en_ventana"] = en_ventana
    return out


def generate_signals(df, hora_ventana, pct_tics, k_desplaz, vol_lookback, hold_bars):
    ind = indicators(df, hora_ventana, pct_tics, k_desplaz, vol_lookback, hold_bars)
    close = df["close"]

    cond_tics_bajos = ind["vol_pct_rank"] < pct_tics
    cond_desplaz = ind["ret"] < ind["desplazamiento_umbral"]
    cond_ventana = ind["en_ventana"]

    entries = (cond_ventana & cond_tics_bajos & cond_desplaz).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()

    for i in entry_idx:
        # cierre de la barra anterior a la entrada
        if i == 0:
            continue
        nivel_recuperacion = close_vals[i - 1]
        salida_max = min(i + hold_bars, n - 1)
        salida_idx = salida_max
        for j in range(i + 1, salida_max + 1):
            if close_vals[j] >= nivel_recuperacion:
                salida_idx = j
                break
        exits.iloc[salida_idx] = True

    return entries, exits