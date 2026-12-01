import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_win": (5, 30, "int"),
    "thr_z": (0.2, 1.5, "float"),
    "exit_z": (-0.3, 0.6, "float"),
    "hold_max": (3, 15, "int"),
}


def indicators(df, n_win, thr_z, exit_z, hold_max):
    close = df["close"].astype(float)

    # Rendimientos log barra a barra, usados solo para medir dispersion pasada.
    log_ret = np.log(close / close.shift(1))

    # media_c y s_ret se calculan sobre las n_win barras CERRADAS anteriores
    # a la barra de decision: por eso todo se desplaza un paso (shift(1))
    # antes de aplicar la ventana rodante, sin usar nada de la barra actual.
    media_c = close.shift(1).rolling(n_win, min_periods=n_win).mean()
    s_ret = log_ret.shift(1).rolling(n_win, min_periods=n_win).std(ddof=1)

    valid = media_c.notna() & s_ret.notna() & (s_ret != 0) & (close > 0) & (media_c > 0)

    z = pd.Series(np.nan, index=df.index)
    z.loc[valid] = np.log(close.loc[valid] / media_c.loc[valid]) / (
        s_ret.loc[valid] * np.sqrt(n_win)
    )

    out = pd.DataFrame(
        {
            "media_c": media_c,
            "s_ret": s_ret,
            "z": z,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_win, thr_z, exit_z, hold_max):
    ind = indicators(df, n_win, thr_z, exit_z, hold_max)
    z = ind["z"]
    hour = df.index.hour

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    bars_held = 0
    pending_exit = False  # salida disparada en una barra de hora 00, aplazada

    for i in range(n):
        h = hour[i]
        z_i = z.iloc[i]

        if in_pos:
            bars_held += 1

            exit_signal = pending_exit
            if not exit_signal:
                time_exit = bars_held >= hold_max
                z_exit = (not np.isnan(z_i)) and (z_i >= exit_z)
                exit_signal = time_exit or z_exit

            if exit_signal:
                if h == 0:
                    # ambas salidas (umbral o tope) se trasladan a la
                    # siguiente barra operable si caen en hora 00.
                    pending_exit = True
                else:
                    exits.iloc[i] = True
                    in_pos = False
                    bars_held = 0
                    pending_exit = False
            else:
                pending_exit = False
        else:
            # nunca se entra en una barra de hora 00; solo en bloques 04 u 08.
            if h in (4, 8) and not np.isnan(z_i) and z_i <= -thr_z:
                entries.iloc[i] = True
                in_pos = True
                bars_held = 0
                pending_exit = False

    return entries, exits