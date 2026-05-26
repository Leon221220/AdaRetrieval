import json
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from transformers import AutoTokenizer, AutoModel

# --- 全局修改 Matplotlib 配置，适配顶会论文风格 ---
plt.rcParams.update({
    "font.family": "serif",           
    "font.serif": ["Times New Roman"],
    "font.size": 12,                  
    "axes.titlesize": 14,             
    "axes.labelsize": 12,             
    "xtick.labelsize": 10,            
    "ytick.labelsize": 10,
    "legend.fontsize": 11,            
    "axes.linewidth": 1.0,            
    "figure.dpi": 300                 
})

# 1. 数据加载函数
def load_texts_from_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    texts = [f"{item.get('context', '')} {item.get('question', '')}" for item in data]
    return texts

# 2. 数据平衡函数 (新增)
def balance_embeddings(emb1, emb2, random_state=42):
    """
    通过随机下采样，让两个特征矩阵的样本数对齐到最小值
    """
    np.random.seed(random_state)
    min_size = min(len(emb1), len(emb2))
    
    idx1 = np.random.choice(len(emb1), min_size, replace=False)
    idx2 = np.random.choice(len(emb2), min_size, replace=False)
    
    print(f"Balanced size: {min_size} samples per class.")
    return emb1[idx1], emb2[idx2], min_size

# 3. Qwen2.5 激活特征提取函数
def get_qwen_activations(texts, model_name="Qwen/Qwen2.5-7B", batch_size=8, max_length=512):
    print(f"Loading Tokenizer and Model from: {model_name}...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModel.from_pretrained(
        model_name, 
        device_map="auto" if device == "cuda" else None,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        trust_remote_code=True
    )
    model.eval()
    if device == "cpu":
        model.to(device)

    all_embeddings = []
    print(f"Extracting activations for {len(texts)} texts...")
    
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        inputs = tokenizer(
            batch_texts, 
            padding=True, 
            truncation=True, 
            max_length=max_length, 
            return_tensors="pt"
        ).to(model.device)
        
        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True)
            last_hidden_state = outputs.hidden_states[-1] 
            
            attention_mask = inputs['attention_mask'].unsqueeze(-1)
            sum_embeddings = torch.sum(last_hidden_state * attention_mask, dim=1)
            sum_mask = torch.clamp(attention_mask.sum(dim=1), min=1e-9)
            mean_pooled = sum_embeddings / sum_mask
            
            all_embeddings.append(mean_pooled.cpu().numpy())
            
        print(f"Processed {min(i + batch_size, len(texts))}/{len(texts)}")

    return np.vstack(all_embeddings)

# 4. 主流程
def main():
    model_name_or_path = "/userhome/huggingface/Qwen2.5-7B-Instruct/" 
    
    target_train_path = '/code/data/FOLIO/train.json' 
    target_test_path = '/code/data/FOLIO/dev.json'    
    source_train_path = '/code/data/ProofWriter/dev.json'  

    print("Loading text data...")
    target_train_texts = load_texts_from_json(target_train_path)
    target_test_texts = load_texts_from_json(target_test_path)
    source_texts = load_texts_from_json(source_train_path)

    all_texts = target_train_texts + target_test_texts + source_texts
    all_activations = get_qwen_activations(all_texts, model_name=model_name_or_path, batch_size=4)
    
    len_tgt_train = len(target_train_texts)
    len_tgt_test = len(target_test_texts)
    
    emb_target_train = all_activations[:len_tgt_train]
    emb_target_test = all_activations[len_tgt_train : len_tgt_train + len_tgt_test]
    emb_source = all_activations[len_tgt_train + len_tgt_test:]

    # ================= 数据平衡 =================
    print("\nBalancing classes for In-domain plot...")
    bal_tgt_train_in, bal_tgt_test_in, size_in = balance_embeddings(emb_target_train, emb_target_test)

    print("Balancing classes for Cross-domain plot...")
    bal_source_cross, bal_tgt_train_cross, size_cross = balance_embeddings(emb_source, emb_target_train)
    # ============================================

    print("\nPerforming t-SNE dimensionality reduction...")
    
    # (a) 同域数据 (Balanced)
    in_domain_features = np.vstack((bal_tgt_train_in, bal_tgt_test_in))
    tsne_in = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto')
    in_domain_2d = tsne_in.fit_transform(in_domain_features)
    
    target_train_2d_in = in_domain_2d[:size_in]
    target_test_2d_in = in_domain_2d[size_in:]

    # (b) 跨域数据 (Balanced)
    cross_domain_features = np.vstack((bal_source_cross, bal_tgt_train_cross))
    tsne_cross = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto')
    cross_domain_2d = tsne_cross.fit_transform(cross_domain_features)
    
    source_2d_cross = cross_domain_2d[:size_cross]
    target_train_2d_cross = cross_domain_2d[size_cross:]

    print("Plotting figures...")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    color_target_train = '#4C72B0'  
    color_target_test = '#DD8452'   
    color_source = '#55A868'        

    # 子图 1: 同域可视化
    axes[0].scatter(target_train_2d_in[:, 0], target_train_2d_in[:, 1], 
                    label='Target Domain (Train)', 
                    alpha=0.75, c=color_target_train, s=35, edgecolors='white', linewidths=0.5)
    axes[0].scatter(target_test_2d_in[:, 0], target_test_2d_in[:, 1], 
                    label='Target Domain (Test)', 
                    alpha=0.75, c=color_target_test, s=35, edgecolors='white', linewidths=0.5)
    axes[0].set_title('(a) In-domain Representation (Balanced)')
    
    # 子图 2: 跨域可视化
    axes[1].scatter(source_2d_cross[:, 0], source_2d_cross[:, 1], 
                    label='Source Domain', 
                    alpha=0.75, c=color_source, s=35, edgecolors='white', linewidths=0.5)
    axes[1].scatter(target_train_2d_cross[:, 0], target_train_2d_cross[:, 1], 
                    label='Target Domain (Train)', 
                    alpha=0.75, c=color_target_train, s=35, edgecolors='white', linewidths=0.5)
    axes[1].set_title('(b) Cross-domain Representation (Balanced)')

    for ax in axes:
        ax.set_xlabel('t-SNE Dimension 1')
        ax.set_ylabel('t-SNE Dimension 2')
        ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.5, color='gray')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.legend(frameon=False, loc='best')

    plt.tight_layout()
    plt.savefig('qwen2_5_tsne.pdf', format='pdf', bbox_inches='tight')
    plt.savefig('qwen2_5_tsne.png', dpi=300, bbox_inches='tight')
    
    print("Done! Saved as qwen2_5_tsne_balanced.png and .pdf")

if __name__ == '__main__':
    main()