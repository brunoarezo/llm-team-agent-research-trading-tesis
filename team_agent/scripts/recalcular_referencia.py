"""Rellena el contraste con comprar y mantener en las estrategias anteriores.

`decisions/0039` añadió la comparación con no hacer nada, pero las estrategias
evaluadas antes no la tienen. No hace falta re-correr nada: desde
`decisions/0031` se guardan el código, los parámetros y las series, así que se
puede recomputar.

    python -m team_agent.scripts.recalcular_referencia [--aplicar]

Se recalcula **solo** el contraste. Nada más del informe se toca: recomputar un
gate con el código de hoy sobre una estrategia juzgada con el de ayer mezclaría
dos configuraciones en la misma fila, que es justo lo que `config_sha` existe
para hacer visible.
"""

from __future__ import annotations

import argparse
import json

from team_agent.agents.code_contract import compile_strategy
from team_agent.analysis.carga import cargar
from team_agent.backtesting.referencia import contrastar, contrastar_par
from team_agent.data.provider import SplitProvider
from team_agent.config.settings import DATA_SOURCE
from team_agent.persistence.db import connect


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment-dir", default="experiment")
    # La fuente NO se pasa a mano: cada sesion registra la suya, y usar otra
    # daria un contraste contra precios distintos de los que se evaluaron.
    ap.add_argument("--aplicar", action="store_true")
    a = ap.parse_args()

    conn = connect(f"{a.experiment_dir}/experiment.db")
    pendientes = conn.execute(
        """SELECT v.id, v.strategy_id, COALESCE(se.data_source, ?) AS fuente
           FROM validation_reports v
           JOIN strategies st ON st.id = v.strategy_id
           LEFT JOIN sessions se
             ON se.team = st.team AND se.session_num = st.session_num
           WHERE v.sharpe_sin_habilidad IS NULL""", (DATA_SOURCE,)
    ).fetchall()
    print(f"{len(pendientes)} informes sin contraste")

    proveedores: dict[str, SplitProvider] = {}
    hechos = fallidos = 0

    for fila in pendientes:
        try:
            e = cargar(fila["strategy_id"], a.experiment_dir)
            if not e.codigo or not e.params or "outsample" not in e.tramos:
                print(f"  {fila['strategy_id']}: sin código o sin backtest, se salta")
                continue
            fuente = fila["fuente"]
            datos = proveedores.setdefault(fuente, SplitProvider(source=fuente))

            # Un par se compila y se contrasta distinto (decisions/0043).
            par = "-" in e.simbolo
            modulo = compile_strategy(e.codigo, es_par=par)
            if par:
                pata_a, pata_b = e.simbolo.split("-")
                sa = datos.get(pata_a, e.timeframe)
                sb = datos.get(pata_b, e.timeframe)
                comun = sa.out_of_sample.index.intersection(sb.out_of_sample.index)
                oos_a, oos_b = sa.out_of_sample.loc[comun], sb.out_of_sample.loc[comun]
                señales = modulo.generate_signals(oos_a, oos_b, **e.params)
                dentro, fuera_s = señales[0] | señales[2], señales[1] | señales[3]
                c = contrastar_par(oos_a, oos_b, e.fuera.retornos, dentro,
                                   fuera_s, e.timeframe)
            else:
                split = datos.get(e.simbolo, e.timeframe)
                ent, sal = modulo.generate_signals(split.out_of_sample, **e.params)
                c = contrastar(split.out_of_sample, e.fuera.retornos, ent, sal,
                               e.timeframe)
        except Exception as exc:  # noqa: BLE001 — se informa y se sigue
            fallidos += 1
            print(f"  {fila['strategy_id']}: {type(exc).__name__}: {str(exc)[:70]}")
            continue

        print(f"  {e.nombre[:34]:36s} f={c.tiempo_en_mercado:4.0%}  "
              f"Sharpe {c.sharpe_estrategia:5.2f} | azar {c.sharpe_sin_habilidad:5.2f} "
              f"-> {c.exceso_sharpe:+5.2f} | B&H {c.sharpe_referencia:5.2f} "
              f"-> {c.exceso_sobre_comprar_y_mantener:+5.2f}"
              f"{'  [menos caida]' if c.reduce_la_caida else ''}")
        hechos += 1

        if a.aplicar:
            conn.execute(
                """UPDATE validation_reports
                   SET tiempo_en_mercado=?, retorno_referencia=?, sharpe_referencia=?,
                       sharpe_sin_habilidad=?, dd_estrategia=?, dd_referencia=?
                   WHERE id=?""",
                (c.tiempo_en_mercado, c.retorno_referencia, c.sharpe_referencia,
                 c.sharpe_sin_habilidad, c.dd_estrategia, c.dd_referencia,
                 fila["id"]),
            )

    if a.aplicar:
        conn.commit()
        print(f"\nAplicado a {hechos} informes ({fallidos} fallidos).")
    else:
        print(f"\n{hechos} calculables, {fallidos} fallidos "
              "(simulacion; usa --aplicar para escribir)")


if __name__ == "__main__":
    main()
