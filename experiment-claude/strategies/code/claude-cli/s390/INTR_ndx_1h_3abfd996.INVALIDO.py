import numpy as np
import pandas as pd

PARAM_SPACE = {
    "umbral_gap": (0.5, 3.0, "float"),
    "vol_ventana": (10, 60, "int"),
    "ma_larga": (20, 100, "int"),
    "cont_frac": (0.3, 0.9, "float"),
    "hold_barras": (2, 10, "int"),
}


def _first_bar_mask(df):
    dates = pd.Series(df.index.date, index=df.index)
    prev_dates = dates.shift(1)
    first = (dates != prev_dates)
    first.iloc[0] = True
    return first


def _last_bar_mask(df):
    dates = pd.Series(df.index.date, index=df.index)
    # posición (desde el final) de cada barra dentro de su propia sesión,
    # calculada solo con las fechas (estructura del calendario, no con precios futuros)
    rank_from_end = dates.groupby(dates).cumcount(ascending=False)
    return rank_from_end == 0


def indicators(df, umbral_gap, vol_ventana, ma_larga, cont_frac, hold_barras):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    bar_ret = np.log(close / prev_close)

    # volatilidad de barra calculada SOLO con barras pasadas cerradas (excluye la barra actual,
    # para que el propio hueco no infle su propio umbral de disparo)
    vol_bar = bar_ret.shift(1).rolling(vol_ventana).std()

    # retorno de hueco de apertura: log(open actual / close de la sesion anterior)
    gap_ret = np.log(open_ / prev_close)

    sma_larga = close.rolling(ma_larga).mean()

    rng = (high - low)
    body_down = (open_ - close)
    body_down_frac = np.where(rng > 0, body_down / rng, 0.0)
    body_down_frac = pd.Series(body_down_frac, index=df.index)

    first_bar = _first_bar_mask(df)
    last_bar = _last_bar_mask(df)

    out = pd.DataFrame(index=df.index)
    out["bar_ret"] = bar_ret
    out["vol_bar"] = vol_bar
    out["gap_ret"] = gap_ret
    out["gap_z"] = gap_ret / vol_bar.replace(0, np.nan)
    out["sma_larga"] = sma_larga
    out["body_down_frac"] = body_down_frac
    out["first_bar"] = first_bar.astype(float)
    out["last_bar"] = last_bar.astype(float)
    out["hold_barras"] = float(hold_barras)
    out["cont_frac_param"] = float(cont_frac)
    out["umbral_gap_param"] = float(umbral_gap)
    return out


def generate_signals(df, umbral_gap, vol_ventana, ma_larga, cont_frac, hold_barras):
    ind = indicators(df, umbral_gap, vol_ventana, ma_larga, cont_frac, hold_barras)

    close = df["close"]
    low = df["low"]

    first_bar = ind["first_bar"] > 0.5
    last_bar = ind["last_bar"] > 0.5
    gap_z = ind["gap_z"]
    sma_larga = ind["sma_larga"]
    body_down_frac = ind["body_down_frac"]

    valid = gap_z.notna() & sma_larga.notna()

    entry_condition = (
        first_bar
        & valid
        & (gap_z < -umbral_gap)
        & (close > sma_larga)
        & (body_down_frac <= cont_frac)
    )

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_cond_arr = entry_condition.to_numpy()
    last_bar_arr = last_bar.to_numpy()
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()

    in_position = False
    entry_idx = -1
    entry_low = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            stop_hit = close_arr[i] < entry_low
            time_hit = bars_in_trade >= hold_barras
            session_end = bool(last_bar_arr[i])
            if stop_hit or time_hit or session_end:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                bars_in_trade = 0
            # no se evaluan nuevas entradas en la misma barra en la que se esta en posicion
            continue

        if entry_cond_arr[i]:
            entries[i] = True
            in_position = True
            entry_idx = i
            entry_low = low_arr[i]
            bars_in_trade = 0
            # si la barra de entrada es tambien la ultima de la sesion, se cierra en el acto
            if bool(last_bar_arr[i]):
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_low = np.nan
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits