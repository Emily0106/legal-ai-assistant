import os, re, requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

URLS = [
  "https://vanban.chinhphu.vn/?classid=1&docid=198540&pageid=27160&typegroupid=3",
"https://vanban.chinhphu.vn/?docid=178127&pageid=27160",
"https://vanban.chinhphu.vn/?docid=171410&pageid=27160",
"https://vanban.chinhphu.vn/?docid=180606&pageid=27160",
"https://vanban.chinhphu.vn/?docid=201967&pageid=27160",
"https://vanban.chinhphu.vn/?docid=201650&pageid=27160",
"https://vanban.chinhphu.vn/?docid=182152&pageid=27160",
"https://vanban.chinhphu.vn/?docid=182925&pageid=27160",
"https://vanban.chinhphu.vn/?docid=195056&pageid=27160",
"https://vanban.chinhphu.vn/?docid=195119&pageid=27160",
"https://vanban.chinhphu.vn/?docid=208813&pageid=27160",
"https://vanban.chinhphu.vn/default.aspx?docid=185028&pageid=27160",
"https://vanban.chinhphu.vn/default.aspx?docid=200108&pageid=27160",
"https://vanban.chinhphu.vn/?docid=179249&pageid=27160",
"https://vanban.chinhphu.vn/default.aspx?docid=199334&pageid=27160",
"https://vanban.chinhphu.vn/?docid=205182&pageid=27160",
"https://vanban.chinhphu.vn/?docid=198341&pageid=27160",
"https://vanban.chinhphu.vn/?docid=205950&pageid=27160",
"https://vanban.chinhphu.vn/?classid=0&docid=210536&pageid=27160",
"https://vanban.chinhphu.vn/?docid=202215&pageid=27160",
"https://vanban.chinhphu.vn/default.aspx?docid=178610&pageid=27160",
"https://vanban.chinhphu.vn/default.aspx?docid=181700&pageid=27160",
"https://vanban.chinhphu.vn/default.aspx?docid=202834&pageid=27160",

"https://vanban.chinhphu.vn/?docid=183536&pageid=27160",
"https://vanban.chinhphu.vn/?docid=181252&pageid=27160",
"https://vanban.chinhphu.vn/default.aspx?docid=183740&pageid=27160",
"https://vanban.chinhphu.vn/?docid=205413&pageid=27160",
"https://vanban.chinhphu.vn/default.aspx?docid=204826&pageid=27160",
"https://vanban.chinhphu.vn/default.aspx?docid=201350&pageid=27160",
"https://vanban.chinhphu.vn/?classid=1&docid=205229&orggroupid=4&pageid=27160",
"https://vanban.chinhphu.vn/?docid=206136&pageid=27160",
"https://vanban.chinhphu.vn/?docid=210820&pageid=27160",
"https://vanban.chinhphu.vn/?docid=212777&pageid=27160",
"https://congbao.chinhphu.vn/tai-ve-van-ban-so-45-2019-qh14-30232-29070?format=pdf"

]

OUT_DIR = "data/pdf/pdf_legal"
os.makedirs(OUT_DIR, exist_ok=True)

sess = requests.Session()
sess.headers["User-Agent"] = "Mozilla/5.0"

for u in URLS:
    html = sess.get(u, timeout=30).text
    soup = BeautifulSoup(html, "html.parser")

    # Link file đính kèm thường trỏ về datafiles.chinhphu.vn
    a = soup.select_one('a[href*="datafiles.chinhphu.vn"]')
    if not a:
        print("NO ATTACHMENT:", u)
        continue

    pdf_url = urljoin(u, a.get("href"))
    fname = pdf_url.split("/")[-1].split("?")[0]
    path = os.path.join(OUT_DIR, fname)

    r = sess.get(pdf_url, timeout=60)
    r.raise_for_status()
    with open(path, "wb") as f:
        f.write(r.content)

    print("DOWNLOADED:", path)
