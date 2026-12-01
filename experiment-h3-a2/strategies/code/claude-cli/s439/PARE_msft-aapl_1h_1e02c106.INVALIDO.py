import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "base_len": (20, 300, "int"),
    "z_in": (1.2, 4.0, "float"),
    "min_bps": (10, 80, "int"),
    "act_hi": (1.2, 3.2, "float"),
    "max_bars": (3, 25, "int"),
}

# Constantes internas (no son libres: no cambian la forma de la señal lo
# suficiente como para justificar un quinto/sexto/séptimo parámetro propio,
# se fijan en valores razonables dentro de los rangos sugeridos por la idea).
_DIV_N = 2        # barras para medir qué pata se movió más
_ACT_LO = 1.1      # techo de actividad "normal" en la pata que NO divergió
_Z_OUT = 0.3       # z-score de salida por reversión
_STOP_MULT = 1.8   # stop_z = z_in * _STOP_MULT (si z_in=2.2 -> stop_z=3.96)


def indicators(df_a, df_b, base_len, z_in, min_bps, act_hi, max_bars):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)
    vol_a = df_a["volume"].astype(float)
    vol_b = df_b["volume"].astype(float)

    # spread log y su z-score, usando solo info cerrada hasta t
    b = np.log(close_a) - np.log(close_b)
    m = b.rolling(base_len, min_periods=base_len).mean()
    s = b.rolling(base_len, min_periods=base_len).std()
    z = (b - m) / s.replace(0.0, np.nan)
    d_bps = (b - m).abs() * 10000.0

    # actividad de tics: volumen de la barra t / media de las act_len
    # barras PREVIAS (se excluye la barra t, por eso el shift(1))
    act_len = base_len
    act_a = vol_a / vol_a.rolling(act_len, min_periods=act_len).mean().shift(1)
    act_b = vol_b / vol_b.rolling(act_len, min_periods=act_len).mean().shift(1)

    # qué pata se movió más en las últimas _DIV_N barras (shift usa pasado)
    ret_a = np.log(close_a) - np.log(close_a.shift(_DIV_N))
    ret_b = np.log(close_b) - np.log(close_b.shift(_DIV_N))
    divergent_is_a = ret_a.abs() > ret_b.abs()

    act_divergent = act_a.where(divergent_is_a, act_b)
    act_other = act_b.where(divergent_is_a, act_a)

    idio_div = (
        (z.abs() > z_in)
        & (d_bps > min_bps)
        & (act_divergent > act_hi)
        & (act_other < _ACT_LO)
    )

    out = pd.DataFrame(index=df_a.index)
    out["b"] = b
    out["m"] = m
    out["s"] = s
    out["z"] = z
    out["d_bps"] = d_bps
    out["act_a"] = act_a
    out["act_b"] = act_b
    out["ret_a"] = ret_a
    out["ret_b"] = ret_b
    out["divergent_is_a"] = divergent_is_a
    out["idio_div"] = idio_div.fillna(False)
    return out


def generate_signals(df_a, df_b, base_len, z_in, min_bps, act_hi, max_bars):
    ind = indicators(df_a, df_b, base_len, z_in, min_bps, act_hi, max_bars)
    z = ind["z"].to_numpy()
    idio_div = ind["idio_div"].to_numpy()

    n = len(df_a)
    long_entry = np.zeros(n, dtype=bool)
    long_exit = np.zeros(n, dtype=bool)
    short_entry = np.zeros(n, dtype=bool)
    short_exit = np.zeros(n, dtype=bool)

    stop_z = z_in * _STOP_MULT

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    entry_bar = -1

    for i in range(n):
        zt = z[i]
        if math.isnan(zt):
            continue

        if position == 0:
            if idio_div[i]:
                if zt < -z_in:
                    position = 1
                    entry_bar = i
                    long_entry[i] = True
                elif zt > z_in:
                    position = -1
                    entry_bar = i
                    short_entry[i] = True
        else:
            bars_held = i - entry_bar
            exit_now = False
            if abs(zt) < _Z_OUT:
                exit_now = True
            elif bars_held >= max_bars:
                exit_now = True
            elif position == 1 and zt < -stop_z:
                exit_now = True
            elif position == -1 and zt > stop_z:
                exit_now = True

            if exit_now:
                if position == 1:
                    long_exit[i] = True
                else:
                    short_exit[i] = True
                position = 0
                entry_bar = -1

    entries_long = pd.Series(long_entry, index=df_a.index)
    exits_long = pd.Series(long_exit, index=df_a.index)
    entries_short = pd.Series(short_entry, index=df_a.index)
    exits_short = pd.Series(short_exit, index=df_a.index)

    return entries_long, exits_long, entries_short, exits_short