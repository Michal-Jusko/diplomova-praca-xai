import json, sys, os, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cells import CELLS
src_nb, lib, out = sys.argv[1], sys.argv[2], sys.argv[3]
nb = json.load(open(src_nb))
libsrc = open(lib).read()
cells = []
for typ, s in CELLS:
    if s == "__LIBRARY__":
        s = "%%writefile /content/xaisk.py\n" + libsrc.rstrip("\n")
    c = {"cell_type": typ, "metadata": {}, "source": s.splitlines(keepends=True)}
    if typ == "code":
        c["execution_count"] = None; c["outputs"] = []
    cells.append(c)
nb["cells"] = cells
json.dump(nb, open(out, "w"), ensure_ascii=False, indent=1)
print(len(cells), "buniek")
