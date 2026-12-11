"""Read optional question-level baseline evaluations for control parity checks."""
import numpy as np
from common import RESULTS_DIR, FAILURE_MODES, load_jsonl

def load_mcq(run_id):
    path=RESULTS_DIR/run_id/"mcq_questions.jsonl"
    if not path.exists():return None
    rows=load_jsonl(path)
    q=max(row["qid"] for row in rows)+1
    matrix=np.full((len(FAILURE_MODES),q),np.nan)
    for row in rows:matrix[FAILURE_MODES.index(row["fm"]),row["qid"]]=row["p_m3"]
    return {"m3":matrix}
