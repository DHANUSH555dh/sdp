import os

scripts_dir = "germinoma_ldm/scripts"

replacement = """import os
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE,"data")
MODELS = os.path.join(BASE,"models")
OUTPUTS = os.path.join(BASE,"outputs")
"""

for file in os.listdir(scripts_dir):
    path = os.path.join(scripts_dir, file)

    with open(path,"r") as f:
        code=f.read()

    # add path header if not present
    if "BASE =" not in code:
        code = replacement + "\n" + code

    # replace relative folders
    code = code.replace("../data/raw/", 'os.path.join(DATA,"raw")+"/"')
    code = code.replace("../data/processed/", 'os.path.join(DATA,"processed")+"/"')
    code = code.replace("../data/augmented/", 'os.path.join(DATA,"augmented")+"/"')
    code = code.replace("../data/latents/", 'os.path.join(DATA,"latents")+"/"')
    code = code.replace("../models/", 'os.path.join(MODELS,"")')
    code = code.replace("../outputs/", 'os.path.join(OUTPUTS,"")')

    with open(path,"w") as f:
        f.write(code)

print("✅ Paths fixed in all scripts")