from pathlib import Path
import nbformat
from nbclient import NotebookClient

path = Path('notebooks/bpm.ipynb')
book = nbformat.read(path,as_version=4)
NotebookClient(book,timeout=600,kernel_name='python3',record_timing=False).execute()
nbformat.validate(book)
nbformat.write(book,path)
print('Verified',path)
