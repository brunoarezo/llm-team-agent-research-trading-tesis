#!/usr/bin/env bash
# Ablation de memoria (decisions/0078, 0079, 0086).
#
# SE DETIENE SI EL PROVEEDOR SE CAE
#   Cuando la cuota del CLI se agota, una sesion devuelve 0 ideas en segundos.
#   Sin este guardia el bucle quema las iteraciones restantes en minutos y deja
#   filas vacias que hay que excluir despues (decisions/0080). Detenerse permite
#   reanudar mas tarde y pedir solo las que faltan.
set -u
N=${1:-12}
BASE=experiment-claude/experiment.db
cuenta_limpias() {
  ./.venv/Scripts/python.exe - "$BASE" <<'PY'
import sqlite3, sys
c = sqlite3.connect(sys.argv[1]); c.row_factory = sqlite3.Row
n = 0
for r in c.execute("select session_num, n_ideas_generated, dropped_at_coder,"
                   " dropped_at_optimizer, dropped_at_gates from sessions"
                   " where memory_mode='sin_memoria'"):
    ideas = r[1] or 0
    proc = (r[2] or 0) + (r[3] or 0) + (r[4] or 0)
    apr = c.execute("select count(*) from strategies where session_num=?"
                    " and status='ACTIVE'", (r[0],)).fetchone()[0]
    if ideas > 0 and ideas - proc - apr <= 2:
        n += 1
print(n)
PY
}
for i in $(seq 1 "$N"); do
  antes=$(cuenta_limpias)
  echo "===== ablation: sesion $i de $N (limpias acumuladas: $antes) ====="
  PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe -u run_piloto_claude.py \
      --memoria sin_memoria --log experiment-claude/logs/ablation.log
  despues=$(cuenta_limpias)
  if [ "$despues" -le "$antes" ]; then
    echo "ABORTADO: la sesion $i no produjo una sesion limpia."
    echo "  El proveedor probablemente agoto la cuota. Limpias: $despues."
    exit 1
  fi
done
echo "COMPLETO: $(cuenta_limpias) sesiones limpias sin memoria"
