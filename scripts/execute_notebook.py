#!/usr/bin/env python3
"""
execute_notebook.py
Executes Core_Strategies_Weekly_Rotation.ipynb cell by cell using IPython,
capturing stdout and display outputs, and saving them back into the .ipynb file.
"""

import sys
import io
import contextlib
from pathlib import Path
import nbformat as nbf
from IPython.core.interactiveshell import InteractiveShell

PROJECT_ROOT = Path(__file__).resolve().parent.parent
nb_path = PROJECT_ROOT / "Core_Strategies_Weekly_Rotation.ipynb"

with open(nb_path, "r", encoding="utf-8") as f:
    nb = nbf.read(f, as_version=4)

shell = InteractiveShell.instance()

print(f"Executing {nb_path.name} ({len(nb.cells)} cells)...")

execution_count = 1
for i, cell in enumerate(nb.cells):
    if cell.cell_type == "code":
        code = cell.source
        print(f"Running cell {i}...")
        
        stdout_capture = io.StringIO()
        stderr_capture = io.StringIO()
        
        with contextlib.redirect_stdout(stdout_capture), contextlib.redirect_stderr(stderr_capture):
            res = shell.run_cell(code)
            
        stdout_val = stdout_capture.getvalue()
        stderr_val = stderr_capture.getvalue()
        
        cell.outputs = []
        cell.execution_count = execution_count
        execution_count += 1
        
        if stdout_val:
            cell.outputs.append(nbf.v4.new_output(
                output_type="stream",
                name="stdout",
                text=stdout_val
            ))
            
        if stderr_val:
            cell.outputs.append(nbf.v4.new_output(
                output_type="stream",
                name="stderr",
                text=stderr_val
            ))
            
        if res.error_in_exec:
            print(f"Error executing cell {i}: {res.error_in_exec}")
            raise res.error_in_exec
            
        if res.result is not None:
            # If there's an evaluation result (like dataframe display)
            cell.outputs.append(nbf.v4.new_output(
                output_type="execute_result",
                execution_count=cell.execution_count,
                data={
                    "text/plain": repr(res.result)
                }
            ))

with open(nb_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"✓ Successfully executed and saved {nb_path.name}!")
