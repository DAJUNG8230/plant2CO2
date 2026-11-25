from pathlib import Path
from zipfile import ZipFile
from tempfile import TemporaryFile
import shutil
from html.parser import HTMLParser
class Text(HTMLParser):
 def handle_data(self,data):
  if data.strip(): print(data.strip())
for n in ['PSPNet-20261114T054640Z-1-001.zip','SegFormer-B0-20261114T054520Z-1-001.zip','U-Net-20261114T053935Z-1-001.zip']:
 with ZipFile(Path.home()/'Downloads'/n) as outer:
  for f in outer.infolist():
   if f.filename.endswith('.html'):
    print('HTML',f.filename);Text().feed(outer.read(f).decode('utf-8-sig',errors='replace'))
   if not f.filename.endswith('.zip'):continue
   print('\nNESTED',f.filename,flush=True)
   with TemporaryFile() as temp:
    with outer.open(f) as src:shutil.copyfileobj(src,temp)
    temp.seek(0)
    with ZipFile(temp) as z:
     for entry in z.infolist():
      if not entry.is_dir():print(entry.filename,entry.file_size)
     for entry in z.infolist():
      if entry.filename.endswith(('.md','.txt','.json')) and entry.file_size<13000:
       print('DOC',entry.filename,'\n',z.read(entry).decode('utf-8-sig',errors='replace')[:6500])
