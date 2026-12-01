import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (0.5, 3.0, "float"),
    "z_out": (0.05, 1.5, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, z_stop, hold_max):
    # df_a = audusd, df_b = usdcad (según orden de "Instrumentos")
    idx = df_a.index.intersection(df_b.index)

    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    mean_a = log_a.rolling(window=ventana, min_periods=ventana).mean()
    std_a = log_a.rolling(window=ventana, min_periods=ventana).std()
    mean_b = log_b.rolling(window=ventana, min_periods=ventana).mean()
    std_b = log_b.rolling(window=ventana, min_periods=ventana).std()

    z_a = (log_a - mean_a) / std_a
    z_b = (log_b - mean_b) / std_b

    # Suma porque usdcad va invertido respecto al ciclo de riesgo/materias primas
    spread = z_a + z_b

    out = pd.DataFrame(
        {
            "log_audusd": log_a,
            "log_usdcad": log_b,
            "mean_audusd": mean_a,
            "std_audusd": std_a,
            "mean_usdcad": mean_b,
            "std_usdcad": std_b,
            "z_audusd": z_a,
            "z_usdcad": z_b,
            "spread": spread,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, z_stop, hold_max):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, z_stop, hold_max)
    idx = ind.index
    n = len(idx)

    # Solo lectura sobre el array del spread: nunca se muta en sitio,
    # se construyen listas nuevas y al final Series nuevas (evita
    # cualquier problema de arrays de solo lectura tipo copy-on-write).
    spread_vals = ind["spread"].to_numpy()

    entries_long = [False] * n
    exits_long = [False] * n
    entries_short = [False] * n
    exits_short = [False] * n

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_pos = 0
    prev_s = np.nan

    for i in range(n):
        s = spread_vals[i]

        if np.isnan(s):
            prev_s = s
            continue

        if position == 0:
            if i > 0 and not np.isnan(prev_s):
                # Cruce hacia abajo de -z_in: spread barato -> largo spread
                if prev_s >= -z_in and s < -z_in:
                    entries_long[i] = True
                    position = 1
                    bars_in_pos = 0
                # Cruce hacia arriba de +z_in: spread caro -> corto spread
                elif prev_s <= z_in and s > z_in:
                    entries_short[i] = True
                    position = -1
                    bars_in_pos = 0
        else:
            bars_in_pos += 1
            abs_s = abs(s)
            do_exit = (abs_s < z_out) or (abs_s > z_stop) or (bars_in_pos >= hold_max)

            if do_exit:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                bars_in_pos = 0

        prev_s = s

    return (
        pd.Series(entries_long, index=idx, dtype=bool),
        pd.Series(exits_long, index=idx, dtype=bool),
        pd.Series(entries_short, index=idx, dtype=bool),
        pd.Series(exits_short, index=idx, dtype=bool),
    )