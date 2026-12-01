import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (10, 40, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "vol_spike": (1.2, 3.0, "float"),
    "exit_ma": (5, 30, "int"),
    "max_hold": (3, 24, "int"),
}


def indicators(df, vol_lookback, entry_z, vol_spike, exit_ma, max_hold):
    close = df["close"]
    volume = df["volume"]

    # Retorno de la barra normalizado por la volatilidad reciente (causal).
    ret = close.pct_change()
    roll_std = ret.rolling(vol_lookback).std()
    z_score = ret / roll_std

    # Actividad de tics (volumen) respecto a su media móvil reciente.
    vol_ma = volume.rolling(vol_lookback).mean()
    vol_ratio = volume / vol_ma

    # Mínimo de las 3 barras PREVIAS (excluye la barra actual: shift(1) antes
    # de la ventana), para que "cierre por debajo del mínimo" sea una
    # condición que realmente pueda cumplirse y no una tautología.
    prev_min3 = close.shift(1).rolling(3).min()

    # Media móvil usada como nivel de recuperación para la salida.
    ma_exit = close.rolling(exit_ma).mean()

    out = pd.DataFrame(
        {
            "return": ret,
            "roll_std": roll_std,
            "z_score": z_score,
            "vol_ma": vol_ma,
            "vol_ratio": vol_ratio,
            "prev_min3": prev_min3,
            "ma_exit": ma_exit,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_lookback, entry_z, vol_spike, exit_ma, max_hold):
    ind = indicators(df, vol_lookback, entry_z, vol_spike, exit_ma, max_hold)
    close = df["close"]

    # Restricción al horario de sesión de EE. UU. (asume índice en hora
    # local de mercado / Eastern Time, como es habitual en datos horarios
    # de sp500).
    hours = df.index.hour
    session_mask = pd.Series((hours >= 9) & (hours < 16), index=df.index)

    raw_entry = (
        (ind["z_score"] < -entry_z)
        & (ind["vol_ratio"] > vol_spike)
        & (close < ind["prev_min3"])
        & session_mask
    ).fillna(False)

    n = len(df)
    close_vals = close.to_numpy()
    ma_vals = ind["ma_exit"].to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            ma_i = ma_vals[i]
            recovered = (not np.isnan(ma_i)) and (close_vals[i] >= ma_i)
            timed_out = bars_in_trade >= max_hold
            if recovered or timed_out:
                exits_arr[i] = True
                in_position = False

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits