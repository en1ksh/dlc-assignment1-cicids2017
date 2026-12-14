"""Convert the percent-format script (# %% cells) into a Jupyter notebook."""
import sys, re, nbformat
src, dst = sys.argv[1], sys.argv[2]
text = open(src).read()
chunks = re.split(r"^# %%(.*)$", text, flags=re.M)
cells = []
for i in range(1, len(chunks), 2):
    kind, body = chunks[i].strip(), chunks[i + 1].strip("\n")
    if kind == "[markdown]":
        md = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())
        cells.append(nbformat.v4.new_markdown_cell(md.strip()))
    elif body.strip():
        cells.append(nbformat.v4.new_code_cell(body.strip()))
nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
nbformat.write(nb, dst)
print(f"{len(cells)} cells -> {dst}")
