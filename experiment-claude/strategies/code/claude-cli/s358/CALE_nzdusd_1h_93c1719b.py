import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "dia_objetivo": (0, 4, "int"),
    "sem_len": (12, 60, "int"),
    "k_estres": (0.5, 3.0, "float"),
    "hold_bars": (12, 72, "int"),
}


def indicators(df, hora_entrada, dia_objetivo, sem_len, k_estres, hold_bars):
    close = df["close"]
    ret_bar = close.pct_change()

    vol_100 = ret_bar.rolling(100, min_periods=100).std()

    ret_sem = close.pct_change(sem_len)

    hora = df.index.hour
    dow = df.index.dayofweek

    es_barra_objetivo = pd.Series(
        (hora == hora_entrada) & (dow == dia_objetivo), index=df.index
    )

    semana_estresada = ret_sem <= (-k_estres * vol_100)

    out = pd.DataFrame(index=df.index)
    out["ret_bar"] = ret_bar
    out["vol_100"] = vol_100
    out["ret_sem"] = ret_sem
    out["es_barra_objetivo"] = es_barra_objetivo.astype(float)
    out["semana_estresada"] = semana_estresada.astype(float)
    return out


def generate_signals(df, hora_entrada, dia_objetivo, sem_len, k_estres, hold_bars):
    close = df["close"]
    ret_bar = close.pct_change()

    vol_100 = ret_bar.rolling(100, min_periods=100).std()
    ret_sem = close.pct_change(sem_len)

    hora = df.index.hour
    dow = df.index.dayofweek

    es_barra_objetivo = pd.Series(
        (hora == hora_entrada) & (dow == dia_objetivo), index=df.index
    )

    semana_no_estresada = ret_sem > (-k_estres * vol_100)

    entries = (es_barra_objetivo & semana_no_estresada).fillna(False)

    n = len(df)
    entry_idx = np.where(entries.to_numpy())[0]

    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    vol_vals = vol_100.to_numpy()

    for i in entry_idx:
        entrada_precio = close_vals[i]
        limite_tiempo = min(i + hold_bars, n - 1)

        salida_idx = limite_tiempo
        for j in range(i + 1, limite_tiempo + 1):
            vol_j = vol_vals[j]
            if np.isnan(vol_j):
                continue
            ret_acum = (close_vals[j] / entrada_precio) - 1.0
            if ret_acum < (-2.0 * vol_j):
                salida_idx = j
                break

        exits.iloc[salida_idx] = True

    return entries, exits