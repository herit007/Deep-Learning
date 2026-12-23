"""Run the whole notebook, export HTML and zip everything for submission."""
import shutil, subprocess, sys

def nb(*args):
    subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", *args, "DL_PR6.ipynb"], check=True)

nb("--to", "notebook", "--execute", "--inplace", "--ExecutePreprocessor.timeout=3600")
nb("--to", "html")
shutil.make_archive("../DL_PR6_submission", "zip", ".")
print("Done: ../DL_PR6_submission.zip")
