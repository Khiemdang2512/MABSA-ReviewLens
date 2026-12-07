import os
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# Set style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family'] = 'DejaVu Sans'

df = pd.read_csv('data/amazon_multimodal_processed.csv')

pos_sample = df[df['sentiment'] == 'POSITIVE'].iloc[0]
neu_sample = df[df['sentiment'] == 'NEUTRAL'].iloc[0]
neg_sample = df[df['sentiment'] == 'NEGATIVE'].iloc[0]

samples = [pos_sample, neu_sample, neg_sample]
titles = ['Mau 1: Tich cuc (POSITIVE)', 'Mau 2: Trung lap (NEUTRAL)', 'Mau 3: Tieu cuc (NEGATIVE)']
colors = ['#2ca02c', '#1f77b4', '#d62728']

fig, axes = plt.subplots(1, 3, figsize=(15, 6))

for ax, s, title, col in zip(axes, samples, titles, colors):
    img_path = os.path.join('data/images', f"{s['product_id']}.jpg")
    if os.path.exists(img_path):
        im = Image.open(img_path)
        ax.imshow(im)
    ax.axis('off')
    
    info_text = (
        f"{title}\n"
        f"Product: {s['product_name'][:38]}...\n"
        f"Rating: {s['rating']} stars - Aspect: {s['aspect']}\n"
        f"Review: \"{str(s['review_title'])[:35]}...\""
    )
    ax.set_title(info_text, fontsize=10, fontweight='bold', color=col, pad=8)

plt.suptitle('Minh hoa cac mau san pham da phuong thuc thuc te (Anh + Danh gia) tu tap du lieu Amazon Sales', fontsize=12, fontweight='bold', y=0.98)
plt.tight_layout()
os.makedirs('figures', exist_ok=True)
plt.savefig('figures/fig12_sample_multimodal_products.png', dpi=300)
plt.close()
print('Generated figures/fig12_sample_multimodal_products.png successfully!')

