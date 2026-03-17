"""
Quick-fix script: patches covidCnn.py to use the non-blocking matplotlib Agg backend.
Run this ONCE, then run covidCnn.py normally.
"""
import os
import sys

# Force UTF-8 output so emoji prints correctly
sys.stdout.reconfigure(encoding='utf-8')

script_dir = os.path.dirname(os.path.abspath(__file__))
target = os.path.join(script_dir, "covidCnn.py")

with open(target, "r", encoding="utf-8") as f:
    content = f.read()

# --- Fix 1: Add matplotlib.use('Agg') before matplotlib.pyplot import ---
OLD = "import matplotlib.pyplot as plt"
NEW = (
    "import matplotlib\n"
    "matplotlib.use('Agg')  # Non-blocking backend: saves plots to .png, no popup windows\n"
    "import matplotlib.pyplot as plt"
)

if "matplotlib.use('Agg')" in content:
    print("Already patched - matplotlib Agg backend already set. No change needed.")
else:
    if OLD in content:
        content = content.replace(OLD, NEW, 1)
        print("Fix applied: matplotlib.use('Agg') added before pyplot import.")
    else:
        print("WARNING: Could not find 'import matplotlib.pyplot as plt' - check the file manually.")

with open(target, "w", encoding="utf-8") as f:
    f.write(content)

print("\nDone! Now run covidCnn.py - no more popup windows blocking training.")
print("All plots will be saved as .png files in the same folder as the script.")
