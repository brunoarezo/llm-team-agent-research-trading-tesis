import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n": (5, 30, "int"),
    "toques": (2, 40, "int"),
    "hold": (20, 85, "int"),
}


def _true_range(high, low, close):
    prev_close = np.empty_like(close)
    prev_close[0] = np.nan
    prev_close[1:] = close[:-1]
    tr = np.maximum(
        high - low,
        np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)),
    )
    return tr


def indicators(df, n, toques, hold):
    n = int(n)
    toques = int(toques)
    hold = int(hold)

    # Copias explicitas y escribibles: nunca modificar vistas de solo lectura
    # que puedan venir de df.values / bloques internos de pandas.
    high = np.array(df["high"].to_numpy(dtype=float), copy=True)
    low = np.array(df["low"].to_numpy(dtype=float), copy=True)
    close = np.array(df["close"].to_numpy(dtype=float), copy=True)
    length = len(df)

    tr = _true_range(high, low, close)
    tr_series = pd.Series(tr, index=df.index)

    # ATR50 conocido al cierre de la barra anterior (no usa la barra t).
    atr50 = tr_series.rolling(50, min_periods=50).mean().shift(1)
    atr50 = np.array(atr50.to_numpy(dtype=float), copy=True)

    # nivel_t = maximo de los high de las n barras cerradas ANTERIORES a t
    # (ventana de n barras terminada en t-1, sin incluir t).
    high_series = pd.Series(high, index=df.index)
    nivel = high_series.rolling(n, min_periods=n).max().shift(1)
    nivel = np.array(nivel.to_numpy(dtype=float), copy=True)

    # t_obs: cuantas de las 500 barras cerradas anteriores a t tuvieron su
    # high dentro de +/- 0.15*ATR50 del nivel_t. Tolerancia y ventana fijas
    # por diseno (no son parametros libres: cambiarlas no forma parte de la
    # idea operativa, son constantes literales del eje).
    tol = 0.15
    window = 500
    t_obs = np.full(length, np.nan)
    for i in range(length):
        lvl = nivel[i]
        a = atr50[i]
        if np.isnan(lvl) or np.isnan(a) or a <= 0:
            continue
        start = max(0, i - window)
        end = i  # excluye la barra i misma: solo barras cerradas anteriores
        if end <= start:
            t_obs[i] = 0.0
            continue
        seg = high[start:end]
        band = tol * a
        t_obs[i] = float(np.sum(np.abs(seg - lvl) <= band))

    out = pd.DataFrame(
        {
            "nivel": nivel,
            "atr50": atr50,
            "t_obs": t_obs,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n, toques, hold):
    n = int(n)
    toques = int(toques)
    hold = int(hold)

    ind = indicators(df, n, toques, hold)
    nivel = np.array(ind["nivel"].to_numpy(dtype=float), copy=True)
    t_obs = np.array(ind["t_obs"].to_numpy(dtype=float), copy=True)
    close = np.array(df["close"].to_numpy(dtype=float), copy=True)
    length = len(df)

    # Hora de broker de cada barra, para la regla de medianoche.
    hours = np.array(df.index.hour, dtype=int, copy=True)

    valid = ~np.isnan(nivel) & ~np.isnan(t_obs)
    raw_entry = valid & (close > nivel) & (t_obs >= toques)

    entries_arr = np.zeros(length, dtype=bool)
    for i in range(length):
        if not raw_entry[i]:
            continue
        if hours[i] == 0:
            # Regla de medianoche en la entrada: la barra 00:00 no es
            # operable; la senal se ejecuta al cierre de la barra 04:00
            # siguiente, y se descarta si alli el cierre ya no supera nivel_t.
            j = i + 1
            if j < length and hours[j] == 4 and close[j] > nivel[i]:
                entries_arr[j] = True
        else:
            entries_arr[i] = True

    exits_arr = np.zeros(length, dtype=bool)
    entry_positions = np.where(entries_arr)[0]
    for pos in entry_positions:
        exit_pos = pos + hold
        if exit_pos >= length:
            continue
        if hours[exit_pos] == 0:
            # Regla de medianoche en la salida: se posterga al cierre de la
            # barra 04:00 siguiente.
            exit_pos = exit_pos + 1
            if exit_pos >= length:
                continue
        exits_arr[exit_pos] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits