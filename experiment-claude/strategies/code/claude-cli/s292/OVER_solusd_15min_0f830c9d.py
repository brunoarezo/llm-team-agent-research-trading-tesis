import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (0, 20, "int"),
    "ventana_h": (2, 10, "int"),
    "caida_n": (4, 40, "int"),
    "umbral_caida": (0.5, 4.0, "float"),
    "sma_largo": (50, 400, "int"),
}


def _pertenece_ventana(idx, hora_ini, ventana_h):
    sabado = idx.dayofweek == 5
    hora = idx.hour + idx.minute / 60.0
    hora_fin = hora_ini + ventana_h
    if hora_fin <= 24:
        en_ventana = (hora >= hora_ini) & (hora < hora_fin)
    else:
        en_ventana = (hora >= hora_ini) | (hora < (hora_fin - 24))
    return sabado & en_ventana


def indicators(df, hora_ini, ventana_h, caida_n, umbral_caida, sma_largo):
    close = df["close"]

    ret_1b = close.pct_change()

    ret_acum_n = close.pct_change(caida_n)

    std_ret_n = ret_1b.rolling(caida_n).std().shift(1)

    caida_z = ret_acum_n / std_ret_n.replace(0, np.nan)

    sma_l = close.rolling(sma_largo).mean()

    en_ventana_sabado = pd.Series(
        _pertenece_ventana(df.index, hora_ini, ventana_h), index=df.index
    )

    lunes_reapertura = (df.index.dayofweek == 0) & (df.index.hour == hora_ini) & (
        df.index.minute < 15
    )
    lunes_reapertura = pd.Series(lunes_reapertura, index=df.index)

    out = pd.DataFrame(
        {
            "ret_acum_n": ret_acum_n,
            "std_ret_n": std_ret_n,
            "caida_z": caida_z,
            "sma_largo": sma_l,
            "en_ventana_sabado": en_ventana_sabado.astype(float),
            "lunes_reapertura": lunes_reapertura.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_ini, ventana_h, caida_n, umbral_caida, sma_largo):
    ind = indicators(df, hora_ini, ventana_h, caida_n, umbral_caida, sma_largo)
    close = df["close"]

    cond_ventana = ind["en_ventana_sabado"] > 0
    cond_caida = ind["caida_z"] < -umbral_caida
    cond_regimen = close > ind["sma_largo"]

    entries = (cond_ventana & cond_caida & cond_regimen).fillna(False)

    hold_max = 4 * ventana_h * 24  # límite amplio: hasta ~4 días de barras de 15min

    n = len(df)
    exits = pd.Series(False, index=df.index)
    lunes_reapertura = ind["lunes_reapertura"] > 0

    entry_idx_list = np.where(entries.values)[0]
    std_ret_n_vals = ind["std_ret_n"].values
    close_vals = close.values
    lunes_vals = lunes_reapertura.values

    mult_salida = 3.0  # múltiplo fijo de desviación típica para salida anticipada

    for entry_pos in entry_idx_list:
        start = entry_pos + 1
        if start >= n:
            continue
        entry_price = close_vals[entry_pos]
        std_ref = std_ret_n_vals[entry_pos]
        limite = min(n - 1, start + hold_max)

        exit_pos = None
        for j in range(start, limite + 1):
            if lunes_vals[j]:
                exit_pos = j
                break
            if std_ref is not None and not np.isnan(std_ref) and std_ref > 0:
                ret_desde_entrada = (close_vals[j] - entry_price) / entry_price
                if ret_desde_entrada > mult_salida * std_ref:
                    exit_pos = j
                    break
        if exit_pos is None:
            exit_pos = limite

        exits.iloc[exit_pos] = True

    return entries, exits