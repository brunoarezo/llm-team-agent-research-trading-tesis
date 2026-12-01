import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_window": (4, 24, "int"),
    "n_z": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "max_hold": (6, 60, "int"),
}


def indicators(df_a, df_b, ret_window, n_z, z_in, z_out, max_hold):
    # Solo se usan barras que existen cerradas en ambos marcos (índice común).
    common_index = df_a.index.intersection(df_b.index)
    common_index = common_index.sort_values()

    close_a = df_a["close"].reindex(common_index)
    close_b = df_b["close"].reindex(common_index)

    # Retorno de "un día completo" medido en barras de 2h (shift hacia atrás,
    # nunca hacia adelante): cambio del cierre respecto a ret_window barras antes.
    ret_a = close_a / close_a.shift(ret_window) - 1.0
    ret_b = close_b / close_b.shift(ret_window) - 1.0

    spread = ret_a - ret_b
    spread_mean = spread.rolling(n_z).mean()
    spread_std = spread.rolling(n_z).std()

    zscore = (spread - spread_mean) / spread_std.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "ret_a": ret_a,
            "ret_b": ret_b,
            "spread": spread,
            "spread_mean": spread_mean,
            "spread_std": spread_std,
            "zscore": zscore,
        },
        index=common_index,
    )
    return out


def generate_signals(df_a, df_b, ret_window, n_z, z_in, z_out, max_hold):
    ind = indicators(df_a, df_b, ret_window, n_z, z_in, z_out, max_hold)
    idx = ind.index
    z_vals = ind["zscore"].values
    n = len(idx)

    # Stop por continuación de la dislocación: un margen fijo por encima del
    # umbral de entrada (no es un parámetro libre adicional, depende de z_in).
    z_stop = z_in + 1.0

    long_entries = pd.Series(False, index=idx)
    long_exits = pd.Series(False, index=idx)
    short_entries = pd.Series(False, index=idx)
    short_exits = pd.Series(False, index=idx)

    position = 0  # 0 = plano, 1 = largo spread (largo A / corto B), -1 = corto spread
    bars_in_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if position == 0:
            if not np.isnan(zi):
                if zi < -z_in:
                    long_entries.iloc[i] = True
                    position = 1
                    bars_in_pos = 0
                elif zi > z_in:
                    short_entries.iloc[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            exit_flag = False

            if not np.isnan(zi):
                if position == 1 and (zi >= -z_out or zi < -z_stop):
                    exit_flag = True
                elif position == -1 and (zi <= z_out or zi > z_stop):
                    exit_flag = True

            if bars_in_pos >= max_hold:
                exit_flag = True

            if exit_flag:
                if position == 1:
                    long_exits.iloc[i] = True
                else:
                    short_exits.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return long_entries, long_exits, short_entries, short_exits