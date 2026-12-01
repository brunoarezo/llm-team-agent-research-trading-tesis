import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (12, 20, "int"),
    "n_filtro": (4, 24, "int"),
    "k_caida": (0.5, 4.0, "float"),
    "hold_bars": (4, 40, "int"),
    "dia_entrada": (3, 4, "int"),
}


def indicators(df, hora_entrada, n_filtro, k_caida, hold_bars, dia_entrada):
    close = df["close"]

    ret1 = close.pct_change()
    ret_acum = close.pct_change(n_filtro)
    vol_ref = ret1.rolling(n_filtro * 3).std()
    umbral_caida = -k_caida * vol_ref

    out = pd.DataFrame(index=df.index)
    out["ret_acum"] = ret_acum
    out["vol_ref"] = vol_ref
    out["umbral_caida"] = umbral_caida
    out["dow"] = df.index.dayofweek
    out["hour"] = df.index.hour
    return out


def generate_signals(df, hora_entrada, n_filtro, k_caida, hold_bars, dia_entrada):
    close = df["close"]
    idx = df.index

    ret_acum = close.pct_change(n_filtro)
    ret1 = close.pct_change()
    vol_ref = ret1.rolling(n_filtro * 3).std()
    umbral_caida = -k_caida * vol_ref

    dow = idx.dayofweek
    hour = idx.hour

    es_hora_entrada = (dow == dia_entrada) & (hour == hora_entrada)
    filtro_no_liquidacion = ~(ret_acum < umbral_caida)

    entries = pd.Series(es_hora_entrada & filtro_no_liquidacion, index=idx).fillna(False)

    # Salida: hold_bars barras después de la entrada, o cierre de la última
    # barra del viernes (dow == 4) si llega antes.
    n = len(idx)
    is_friday = (dow == 4)
    # última barra de cada viernes: el siguiente valor de dow ya no es viernes
    # (o es el final de la serie)
    next_dow_is_friday = np.append(is_friday[1:], False)
    last_bar_of_friday = is_friday & (~next_dow_is_friday)

    exits = np.zeros(n, dtype=bool)
    entry_positions = np.where(entries.values)[0]

    for pos in entry_positions:
        target = pos + hold_bars
        if target >= n:
            target = n - 1

        # buscar si hay un cierre de viernes antes del target
        limit = min(target, n - 1)
        segment = last_bar_of_friday[pos + 1: limit + 1]
        friday_close_positions = np.where(segment)[0]
        if len(friday_close_positions) > 0:
            exit_pos = pos + 1 + friday_close_positions[0]
        else:
            exit_pos = target

        exits[exit_pos] = True

    exits = pd.Series(exits, index=idx)

    return entries, exits