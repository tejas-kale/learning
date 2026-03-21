"""Generate all 5 ML learning notebooks for the M5 Forecasting project.
Memory-safe sklearn notebooks: precompute RMSSE norm, del DataFrames before loops,
use compute_rmsse_np (pure numpy) in eval loops to prevent Polars heap growth.
"""
import nbformat as nbf
from pathlib import Path

NBS = Path(__file__).parent

def code(src): return nbf.v4.new_code_cell(src.strip())
def md(src):   return nbf.v4.new_markdown_cell(src.strip())

def write_nb(name, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3", "language": "python", "name": "python3"
    }
    with open(NBS / name, "w") as f:
        nbf.write(nb, f)
    print(f"Wrote {NBS / name}")
