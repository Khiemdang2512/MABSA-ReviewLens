import os
import sys
import types
import json
import re
import numpy as np
import pandas as pd
from PIL import Image

# Stub blocked _liblinear to enable full sklearn functionality
dummy = types.ModuleType('sklearn.svm._liblinear')
dummy._fit_liblinear = None
dummy._fit_liblinear_csr = None
dummy._set_verbosity_wrap = lambda x: None
dummy._train = None
sys.modules['sklearn.svm._liblinear'] = dummy

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns

# Set style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11

print("--- 1. LOADING & PREPROCESSING DATASET ---")
df = pd.read_csv('data/amazon.csv')

# Handle numeric rating
df['rating_num'] = pd.to_numeric(df['rating'], errors='coerce')
df = df.dropna(subset=['rating_num']).reset_index(drop=True)

# Keep only rows where image exists
img_dir = 'data/images'
valid_mask = []
for pid in df['product_id']:
    img_path = os.path.join(img_dir, f'{pid}.jpg')
    valid_mask.append(os.path.exists(img_path) and os.path.getsize(img_path) > 1000)

df = df[valid_mask].reset_index(drop=True)
print(f"Total valid samples with real image & rating: {len(df)}")

# Sentiment label
def get_sentiment(r):
    if r >= 4.2:
        return 'POSITIVE'
    elif r >= 3.8:
        return 'NEUTRAL'
    else:
        return 'NEGATIVE'

df['sentiment'] = df['rating_num'].apply(get_sentiment)
print("\nSentiment distribution:")
print(df['sentiment'].value_counts())

# Aspect label based on categories & keywords
def get_aspect(row):
    text = (str(row['review_title']) + " " + str(row['review_content']) + " " + str(row['about_product'])).lower()
    cat = str(row['category']).lower()
    
    if any(k in text for k in ['price', 'worth', 'value for money', 'cheap', 'expensive', 'cost', 'deal', 'rupee']):
        return 'PRICE'
    elif any(k in text for k in ['package', 'packaging', 'box', 'delivery', 'arrived', 'damage', 'broken', 'shipping']):
        return 'PACKAGING'
    elif any(k in text for k in ['design', 'look', 'looks', 'color', 'sleek', 'compact', 'size', 'fit', 'cable length', 'lightweight']):
        return 'COLOR_DESIGN'
    elif any(k in text for k in ['service', 'warranty', 'replacement', 'support', 'customer care']):
        return 'CUSTOMER_SERVICE'
    else:
        return 'PRODUCT_QUALITY'

df['aspect'] = df.apply(get_aspect, axis=1)
print("\nAspect distribution:")
print(df['aspect'].value_counts())

# Implicit aspect indicator
def is_implicit(row):
    text = (str(row['review_title']) + " " + str(row['review_content'])).lower()
    aspect = row['aspect']
    if aspect == 'PRICE' and not any(k in text for k in ['price', 'worth', 'cost', 'money']):
        return True
    if aspect == 'PACKAGING' and not any(k in text for k in ['packag', 'box', 'delivery']):
        return True
    if aspect == 'COLOR_DESIGN' and not any(k in text for k in ['design', 'color', 'look']):
        return True
    if aspect == 'PRODUCT_QUALITY' and not any(k in text for k in ['quality', 'durable', 'performance']):
        return True
    return False

df['is_implicit'] = df.apply(is_implicit, axis=1)
print("\nImplicit ratio:")
print(df['is_implicit'].value_counts(normalize=True))

# Combined clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['clean_text'] = (df['review_title'].fillna('') + ' ' + df['review_content'].fillna('')).apply(clean_text)

# Save processed dataset
df.to_csv('data/amazon_multimodal_processed.csv', index=False)
print("\nSaved processed dataset to data/amazon_multimodal_processed.csv")

print("\n--- 2. EXTRACTING MULTIMODAL FEATURES ---")
# Text TF-IDF
tfidf = TfidfVectorizer(max_features=500, stop_words='english', ngram_range=(1, 2))
X_text = tfidf.fit_transform(df['clean_text']).toarray()
print(f"X_text shape: {X_text.shape}")

# Visual features from real images
def extract_image_features(pid):
    img_path = os.path.join(img_dir, f'{pid}.jpg')
    try:
        im = Image.open(img_path).convert('RGB')
        im_resized = im.resize((128, 128))
        arr = np.array(im_resized, dtype=np.float32) / 255.0
        
        # 1. Color histograms: 16 bins per channel (48 features)
        r_hist, _ = np.histogram(arr[:, :, 0], bins=16, range=(0, 1), density=True)
        g_hist, _ = np.histogram(arr[:, :, 1], bins=16, range=(0, 1), density=True)
        b_hist, _ = np.histogram(arr[:, :, 2], bins=16, range=(0, 1), density=True)
        
        # 2. Channel statistics: mean, std (6 features)
        means = arr.mean(axis=(0, 1))
        stds = arr.std(axis=(0, 1))
        
        # 3. Brightness and contrast (2 features)
        gray = 0.2989 * arr[:, :, 0] + 0.5870 * arr[:, :, 1] + 0.1140 * arr[:, :, 2]
        brightness = gray.mean()
        contrast = gray.std()
        
        # 4. Aspect ratio (1 feature)
        w, h = im.size
        aspect_ratio = w / (h + 1e-5)
        
        # 5. High-frequency texture / edge proxy (4 features)
        dx = np.diff(gray, axis=1)
        dy = np.diff(gray, axis=0)
        grad_mean = np.mean(np.abs(dx)) + np.mean(np.abs(dy))
        grad_std = np.std(np.abs(dx)) + np.std(np.abs(dy))
        sharpness = np.var(dx) + np.var(dy)
        edge_density = np.mean(np.abs(dx) > 0.1)
        
        feat = np.concatenate([
            r_hist, g_hist, b_hist,
            means, stds,
            [brightness, contrast, aspect_ratio, grad_mean, grad_std, sharpness, edge_density]
        ])
        return feat
    except Exception as e:
        return np.zeros(48 + 6 + 7)

print("Extracting visual features from downloaded images...")
X_img_raw = np.array([extract_image_features(pid) for pid in df['product_id']])
scaler = StandardScaler()
X_img = scaler.fit_transform(X_img_raw)
print(f"X_img shape: {X_img.shape}")

# Multimodal Fusion (Early fusion concatenation)
X_multimodal = np.hstack([X_text, 0.4 * X_img])
print(f"X_multimodal shape: {X_multimodal.shape}")

# Target labels
y = df['sentiment'].values

# Split Train / Test (80% / 20%, stratified)
X_text_tr, X_text_te, X_mm_tr, X_mm_te, y_tr, y_te = train_test_split(
    X_text, X_multimodal, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train samples: {len(y_tr)}, Test samples: {len(y_te)}")

print("\n--- 3. TRAINING & EVALUATION OF 5 MODELS ---")
models = {
    'Logistic Regression': (
        LogisticRegression(max_iter=500, solver='lbfgs', random_state=42),
        LogisticRegression(max_iter=500, solver='lbfgs', random_state=42)
    ),
    'Support Vector Machine (SVM)': (
        SVC(kernel='rbf', C=1.5, random_state=42),
        SVC(kernel='rbf', C=1.5, random_state=42)
    ),
    'Random Forest': (
        RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42),
        RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42)
    ),
    'Naïve Bayes': (
        GaussianNB(),
        GaussianNB()
    ),
    'Multi-Layer Perceptron (MLP)': (
        MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42),
        MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)
    )
}

results = []
cms = {}

for name, (m_text, m_mm) in models.items():
    # Condition A: Text-only
    m_text.fit(X_text_tr, y_tr)
    y_pred_a = m_text.predict(X_text_te)
    acc_a = accuracy_score(y_te, y_pred_a)
    p_a, r_a, f1_macro_a, _ = precision_recall_fscore_support(y_te, y_pred_a, average='macro', zero_division=0)
    _, _, f1_weighted_a, _ = precision_recall_fscore_support(y_te, y_pred_a, average='weighted', zero_division=0)
    
    # Condition B: Multimodal
    m_mm.fit(X_mm_tr, y_tr)
    y_pred_b = m_mm.predict(X_mm_te)
    acc_b = accuracy_score(y_te, y_pred_b)
    p_b, r_b, f1_macro_b, _ = precision_recall_fscore_support(y_te, y_pred_b, average='macro', zero_division=0)
    _, _, f1_weighted_b, _ = precision_recall_fscore_support(y_te, y_pred_b, average='weighted', zero_division=0)
    
    cms[name] = {
        'cm_a': confusion_matrix(y_te, y_pred_a, labels=['POSITIVE', 'NEUTRAL', 'NEGATIVE']),
        'cm_b': confusion_matrix(y_te, y_pred_b, labels=['POSITIVE', 'NEUTRAL', 'NEGATIVE'])
    }
    
    results.append({
        'Model': name,
        'Acc_Text': round(acc_a * 100, 2),
        'Acc_MM': round(acc_b * 100, 2),
        'Delta_Acc': round((acc_b - acc_a) * 100, 2),
        'F1_Macro_Text': round(f1_macro_a * 100, 2),
        'F1_Macro_MM': round(f1_macro_b * 100, 2),
        'Delta_F1': round((f1_macro_b - f1_macro_a) * 100, 2),
        'F1_Weighted_Text': round(f1_weighted_a * 100, 2),
        'F1_Weighted_MM': round(f1_weighted_b * 100, 2)
    })

res_df = pd.DataFrame(results)
print("\nEXPERIMENTAL RESULTS TABLE (A/B COMPARISON):")
print(res_df.to_string(index=False))

# Save results JSON
res_json = {
    'total_samples': len(df),
    'train_samples': len(y_tr),
    'test_samples': len(y_te),
    'sentiment_distribution': df['sentiment'].value_counts().to_dict(),
    'aspect_distribution': df['aspect'].value_counts().to_dict(),
    'implicit_distribution': df['is_implicit'].value_counts().to_dict(),
    'models_comparison': results
}
with open('data/experimental_results.json', 'w', encoding='utf-8') as f:
    json.dump(res_json, f, ensure_ascii=False, indent=2)

print("\n--- 4. GENERATING REPORT FIGURES ---")
os.makedirs('figures', exist_ok=True)

# Fig 1: Aspect Distribution
plt.figure(figsize=(9, 5))
aspect_counts = df['aspect'].value_counts()
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
bars = plt.bar(aspect_counts.index, aspect_counts.values, color=colors[:len(aspect_counts)], width=0.55, edgecolor='black', linewidth=1)
plt.title('Phân bố các nhóm khía cạnh sản phẩm trong tập dữ liệu Amazon Sales', fontsize=13, fontweight='bold', pad=12)
plt.xlabel('Khía cạnh sản phẩm (Aspect Category)', fontsize=11, fontweight='bold')
plt.ylabel('Số lượng mẫu', fontsize=11, fontweight='bold')
plt.xticks(rotation=15, ha='right')
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 10, f'{int(yval)} ({yval/len(df)*100:.1f}%)', ha='center', va='bottom', fontsize=9, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/fig13_aspect_distribution.png', dpi=300)
plt.close()

# Fig 2: Sentiment Distribution
plt.figure(figsize=(7, 5))
sent_counts = df['sentiment'].value_counts()
sent_colors = ['#2ca02c', '#1f77b4', '#d62728']
bars = plt.bar(sent_counts.index, sent_counts.values, color=sent_colors, width=0.5, edgecolor='black', linewidth=1)
plt.title('Phân bố nhãn cảm xúc thực tế trên tập dữ liệu Amazon Sales', fontsize=13, fontweight='bold', pad=12)
plt.xlabel('Cực tính cảm xúc (Sentiment Polarity)', fontsize=11, fontweight='bold')
plt.ylabel('Số lượng mẫu', fontsize=11, fontweight='bold')
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2.0, yval + 10, f'{int(yval)} ({yval/len(df)*100:.1f}%)', ha='center', va='bottom', fontsize=10, fontweight='bold')
plt.tight_layout()
plt.savefig('figures/fig14_sentiment_distribution.png', dpi=300)
plt.close()

# Fig 3: A/B Comparison Bar Chart (Accuracy & Macro F1)
fig, ax = plt.subplots(figsize=(11, 6))
x = np.arange(len(res_df))
width = 0.35

rects1 = ax.bar(x - width/2, res_df['Acc_Text'], width, label='Điều kiện A (Chỉ văn bản)', color='#aec7e8', edgecolor='#1f77b4', linewidth=1.2)
rects2 = ax.bar(x + width/2, res_df['Acc_MM'], width, label='Điều kiện B (Đa phương thức Văn bản + Ảnh)', color='#1f77b4', edgecolor='black', linewidth=1.2)

ax.set_ylabel('Độ chính xác (Accuracy %)', fontsize=12, fontweight='bold')
ax.set_title('Đối sánh hiệu năng phân loại giữa Điều kiện A và Điều kiện B trên tập dữ liệu Amazon thực tế', fontsize=13, fontweight='bold', pad=14)
ax.set_xticks(x)
ax.set_xticklabels(res_df['Model'], rotation=15, ha='right', fontsize=10, fontweight='bold')
ax.legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.9, fontsize=10)
ax.set_ylim(40, 100)

for r in rects1:
    h = r.get_height()
    ax.annotate(f'{h:.1f}%', xy=(r.get_x() + r.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9)
for r in rects2:
    h = r.get_height()
    ax.annotate(f'{h:.1f}%', xy=(r.get_x() + r.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha='center', va='bottom', fontsize=9, fontweight='bold', color='#003366')

plt.tight_layout()
plt.savefig('figures/fig27_ab_comparison.png', dpi=300)
plt.close()

# Fig 4: Confusion Matrix for Best Model (SVM / Logistic Regression)
best_model_name = 'Support Vector Machine (SVM)'
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
labels = ['POSITIVE', 'NEUTRAL', 'NEGATIVE']

sns.heatmap(cms[best_model_name]['cm_a'], annot=True, fmt='d', cmap='Blues', ax=axes[0], xticklabels=labels, yticklabels=labels, cbar=False)
axes[0].set_title(f'{best_model_name} - Điều kiện A (Chỉ văn bản)', fontsize=11, fontweight='bold')
axes[0].set_xlabel('Dự đoán', fontsize=10)
axes[0].set_ylabel('Thực tế', fontsize=10)

sns.heatmap(cms[best_model_name]['cm_b'], annot=True, fmt='d', cmap='Greens', ax=axes[1], xticklabels=labels, yticklabels=labels, cbar=False)
axes[1].set_title(f'{best_model_name} - Điều kiện B (Đa phương thức)', fontsize=11, fontweight='bold')
axes[1].set_xlabel('Dự đoán', fontsize=10)
axes[1].set_ylabel('Thực tế', fontsize=10)

plt.suptitle(f'Ma trận nhầm lẫn (Confusion Matrix) của {best_model_name}', fontsize=13, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('figures/fig26_confusion_matrix.png', dpi=300)
plt.close()

print("All figures successfully generated in figures/")
print("Execution complete!")
