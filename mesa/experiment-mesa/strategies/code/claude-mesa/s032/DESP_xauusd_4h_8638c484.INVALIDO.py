import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_win": (24, 120, "int"),
    "u_mult": (1.0, 1.5, "float"),
    "hold_max": (2, 10, "int"),
}


def _snap_to_multiple_of_6(n_win):
    # El razonamiento exige que cada una de las 6 horas del bróker aporte
    # el mismo número de barras a la ventana: redondeamos al múltiplo de 6
    # más cercano (mínimo 6) sin importar qué entero entregue el buscador.
    n = int(round(n_win / 6.0)) * 6
    return max(6, n)


def indicators(df, n_win, u_mult, hold_max):
    n_win_eff = _snap_to_multiple_of_6(n_win)

    hour = pd.Series(df.index.hour, index=df.index)
    operable = hour != 0

    volume = df["volume"].astype(float)
    close = df["close"].astype(float)

    # VWAP de las ultimas n_win barras
    pv = close * volume
    sum_pv = pv.rolling(n_win_eff, min_periods=n_win_eff).sum()
    sum_vol = volume.rolling(n_win_eff, min_periods=n_win_eff).sum()
    vwap = sum_pv / sum_vol

    # Cuota de volumen de las barras de horas 16 y 20 dentro de la ventana
    ny_mask = hour.isin([16, 20])
    ny_volume = volume.where(ny_mask, 0.0)
    sum_ny_vol = ny_volume.rolling(n_win_eff, min_periods=n_win_eff).sum()
    u_ny = sum_ny_vol / sum_vol

    # Norma propia del instrumento: mediana rodante de las ultimas 500 barras
    # (constante fija, no es un parametro libre)
    med_u = u_ny.rolling(500, min_periods=500).median()

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["operable"] = operable
    out["vwap"] = vwap
    out["u_ny"] = u_ny
    out["med_u"] = med_u
    out["u_ratio"] = u_ny / med_u
    out["close_above_vwap"] = close > vwap
    out["close_below_vwap"] = close < vwap
    out["activity_shift"] = u_ny >= (u_mult * med_u)
    return out


def generate_signals(df, n_win, u_mult, hold_max):
    ind = indicators(df, n_win, u_mult, hold_max)

    operable = ind["operable"].fillna(False).to_numpy()
    price_above = ind["close_above_vwap"].fillna(False).to_numpy()
    price_below = ind["close_below_vwap"].fillna(False).to_numpy()
    activity_shift = ind["activity_shift"].fillna(False).to_numpy()

    raw_entry = operable & price_above & activity_shift

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_idx = -1

    for i in range(n):
        if not in_pos:
            if raw_entry[i]:
                entries[i] = True
                in_pos = True
                entry_idx = i
        else:
            if operable[i]:
                bars_held = i - entry_idx
                time_exit = bars_held >= hold_max
                price_exit = price_below[i]
                if time_exit or price_exit:
                    exits[i] = True
                    in_pos = False
                    entry_idx = -1
            # si la barra no es operable (hora 0), la decision de salida
            # se traslada a la proxima barra operable (hora 4 siguiente)

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits