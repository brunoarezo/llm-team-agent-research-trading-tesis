import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (20, 200, "int"),
    "ultimas_n": (2, 12, "int"),
    "umbral_ext": (0.5, 5.0, "float"),
    "hora_cierre": (14, 21, "int"),
    "hora_salida": (0, 8, "int"),
}


def indicators(df, ma_n, ultimas_n, umbral_ext, hora_cierre, hora_salida):
    close = df["close"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    sobre_ma = close - ma

    ret_ultimas_n = close.pct_change(ultimas_n) * 100.0

    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["sobre_ma"] = sobre_ma
    out["ret_ultimas_n"] = ret_ultimas_n
    out["hora"] = hora
    return out


def generate_signals(df, ma_n, ultimas_n, umbral_ext, hora_cierre, hora_salida):
    close = df["close"]
    n = len(df)

    ind = indicators(df, ma_n, ultimas_n, umbral_ext, hora_cierre, hora_salida)
    ma = ind["ma"]
    ret_ultimas_n = ind["ret_ultimas_n"]
    hora = ind["hora"]

    es_hora_cierre = hora == hora_cierre
    es_hora_salida = hora == hora_salida

    sesgo_alcista = close > ma
    no_extendido = ret_ultimas_n.abs() <= umbral_ext

    entries = es_hora_cierre & sesgo_alcista & no_extendido
    entries = entries.fillna(False)

    exits = pd.Series(False, index=df.index)

    max_barras = 30  # ventana de seguridad para salida forzosa por tiempo

    entry_positions = np.flatnonzero(entries.to_numpy())
    exit_flag_hora = es_hora_salida.to_numpy()

    exit_idx_list = []
    for pos in entry_positions:
        limite = min(pos + max_barras, n - 1)
        salida_pos = None
        for j in range(pos + 1, limite + 1):
            if exit_flag_hora[j]:
                salida_pos = j
                break
        if salida_pos is None:
            salida_pos = limite
        exit_idx_list.append(salida_pos)

    if exit_idx_list:
        exits.iloc[exit_idx_list] = True

    return entries, exits