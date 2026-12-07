import os
import re
import urllib.request
import pandas as pd
from concurrent.futures import ThreadPoolExecutor

df = pd.read_csv('data/amazon.csv')
os.makedirs('data/images', exist_ok=True)

def clean_url(url):
    cleaned = re.sub(r'/images/W/[^/]+/images/', '/images/', str(url))
    return cleaned

headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}

def download_one(row):
    pid = row['product_id']
    raw_url = row['img_link']
    out_file = os.path.join('data/images', f'{pid}.jpg')
    if os.path.exists(out_file) and os.path.getsize(out_file) > 1000:
        return True, pid, out_file
    
    url = clean_url(raw_url)
    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = resp.read()
            if len(data) > 500:
                with open(out_file, 'wb') as f:
                    f.write(data)
                return True, pid, out_file
    except Exception:
        m = re.search(r'/images/I/([A-Za-z0-9_-]+)\.', url)
        if m:
            fallback_url = f'https://m.media-amazon.com/images/I/{m.group(1)}.jpg'
            try:
                req = urllib.request.Request(fallback_url, headers=headers)
                with urllib.request.urlopen(req, timeout=5) as resp:
                    data = resp.read()
                    if len(data) > 500:
                        with open(out_file, 'wb') as f:
                            f.write(data)
                        return True, pid, out_file
            except:
                pass
    return False, pid, None

print(f'Starting download for {len(df)} images...')
with ThreadPoolExecutor(max_workers=15) as ex:
    results = list(ex.map(download_one, [r for _, r in df.iterrows()]))

success = sum(1 for s, _, _ in results if s)
print(f'Completed download: {success}/{len(results)} images successful!')

