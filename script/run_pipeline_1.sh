#!/bin/bash
set -e  # 遇到错误立即停止

# ================= 基础配置 =================
BASE_PATH="/userhome/huggingface"

# 模型配置
MODEL_DIR_NAME="Qwen2.5-3B-Instruct" 
MODEL_SHORT="qwen2.5-3b"
MODEL_PATH="$BASE_PATH/$MODEL_DIR_NAME"

# 定义所有的域、k-shot 数量
DOMAINS=("FOLIO" "ProofWriter" "LogicalDeduction")
K_SHOTS=(1 2 3 4)

# =================================================================
# 新增: 定义要遍历的隐藏层索引
# =================================================================
LAYERS=(5 10 15 20 25 30)

# 任务开关 (方便你自由控制跑哪一部分)
RUN_BASELINE=false
RUN_CROSS_DOMAIN=true

# 确保输出目录存在
mkdir -p ../tmp
mkdir -p ../tsne

echo ">>> Starting Pipeline for $MODEL_DIR_NAME..."

# =================================================================
# 模块：Baseline (Double Query) - 仅依赖 Target 域
# 注：Baseline 不涉及特征提取，因此不需要遍历层数
# =================================================================
if [ "$RUN_BASELINE" = true ]; then
    echo ">>> Phase 1: Running Baseline (Double Query)..."
    for TARGET in "${DOMAINS[@]}"; do
        TARGET_DEV="/code/data/$TARGET/${TARGET}_dev_cot.json"
        
        # 传一个有效的文件路径给它，即便 baseline 逻辑里根本不会用到它们
        DUMMY_PATH="/code/data/$TARGET/${TARGET}_train_cot.json"
        
        TMP_PROMPTS="../tmp/prompts_${MODEL_SHORT}_${TARGET}_repeat.json"
        OUTPUT_FILE="../tmp/results_${MODEL_SHORT}_${TARGET}_repeat.json"

        if [ -f "$OUTPUT_FILE" ]; then
            echo "-----------------------------------------------------------------"
            echo "[Skip] Baseline result already exists for $TARGET."
            echo "       File: $OUTPUT_FILE"
            echo "-----------------------------------------------------------------"
            continue
        fi

        echo "-----------------------------------------------------------------"
        echo "[Task] Model: $MODEL_SHORT | Baseline | Target: $TARGET"
        echo "-----------------------------------------------------------------"
        
        echo "Step 1: Running Selector (Baseline mode)"
        CUDA_VISIBLE_DEVICES=0,1,2,3 python ../step1_selector_mlp.py \
            --model_path "$MODEL_PATH" \
            --source_path "$DUMMY_PATH" \
            --target_train_path "$DUMMY_PATH" \
            --target_test_path "$TARGET_DEV" \
            --output_json "$TMP_PROMPTS" \
            --baseline_double_query

        echo "Step 1 Finished. Cleaning memory for 5 seconds..."
        sleep 5

        echo "Step 2: Running vLLM Inference (Baseline)"
        CUDA_VISIBLE_DEVICES=0,1,2,3 python ../step2_inference.py \
            --model_path "$MODEL_PATH" \
            --input_json "$TMP_PROMPTS" \
            --tp_size 4 \
            --output_file "$OUTPUT_FILE"
            
        echo ">>> Finished Baseline for $TARGET"
        echo ""
    done
fi

# =================================================================
# 模块：跨域检索 (Cross-Domain Retrieval)
# 新增: 在 Domain 和 K-shot 的循环中加入了 LAYER 循环
# =================================================================
if [ "$RUN_CROSS_DOMAIN" = true ]; then
    echo ">>> Phase 2: Running Cross-Domain Retrieval with Layer Ablation..."
    for SOURCE in "${DOMAINS[@]}"; do
        for TARGET in "${DOMAINS[@]}"; do
            
            # 排除同域情况
            if [ "$SOURCE" == "$TARGET" ]; then
                continue
            fi
            
            SOURCE_DATA="/code/data/$SOURCE/${SOURCE}_train_cot.json"
            TARGET_DEV="/code/data/$TARGET/${TARGET}_dev_cot.json"
            TARGET_PSEUDO="/code/data/$TARGET/${TARGET}_train_cot.json"
            
            # 新增的层数遍历
            for LAYER in "${LAYERS[@]}"; do
                for K in "${K_SHOTS[@]}"; do
                    
                    # 更新文件名，加入层数标识，防止被覆盖
                    TMP_PROMPTS="../tmp/prompts_${MODEL_SHORT}_${SOURCE}_to_${TARGET}_${K}shot_layer${LAYER}.json"
                    OUTPUT_FILE="../tmp/results_${MODEL_SHORT}_${SOURCE}_to_${TARGET}_${K}shot_layer${LAYER}.json"
                    TSNE_FILE="../tsne/tsne_comparison_${MODEL_SHORT}_${SOURCE}_${TARGET}_layer${LAYER}.pdf"
                    
                    if [ -f "$OUTPUT_FILE" ]; then
                        echo "================================================================="
                        echo "[Skip] Result already exists for $SOURCE -> $TARGET | Layer $LAYER | ${K}-shot."
                        echo "       File: $OUTPUT_FILE"
                        echo "================================================================="
                        continue 
                    fi
                    
                    echo "================================================================="
                    echo "[Task] Model: $MODEL_SHORT | Transfer: $SOURCE -> $TARGET | Layer: $LAYER | K-shot: $K"
                    echo "================================================================="
                    
                    echo "Step 1: Running Selector"
                    CUDA_VISIBLE_DEVICES=0,1,2,3 python ../step1_selector_mlp.py \
                        --model_path "$MODEL_PATH" \
                        --source_path "$SOURCE_DATA" \
                        --target_train_path "$TARGET_PSEUDO" \
                        --target_test_path "$TARGET_DEV" \
                        --k_shot "$K" \
                        --batch_size 4 \
                        --output_json "$TMP_PROMPTS" \
                        --tsne_output "$TSNE_FILE" \
                        --layer_idx "$LAYER" # 传入当前遍历的层数

                    echo "Step 1 Finished. Cleaning memory for 5 seconds..."
                    sleep 5

                    echo "Step 2: Running vLLM Inference"
                    CUDA_VISIBLE_DEVICES=0,1,2,3 python ../step2_inference.py \
                        --model_path "$MODEL_PATH" \
                        --input_json "$TMP_PROMPTS" \
                        --tp_size 4 \
                        --output_file "$OUTPUT_FILE"
                        
                    echo ">>> Finished $SOURCE -> $TARGET | Layer $LAYER | ${K}-shot"
                    echo ""
                done
            done
        done
    done
fi

echo "All tasks completed successfully!"