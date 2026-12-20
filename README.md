# Antibody-Specific Epitope–Paratope Co-Prediction

Pipeline nghiên cứu dự đoán đồng thời **Epitope (trên kháng nguyên)** và **Paratope (trên kháng thể)** sử dụng **ESM-2 + AbLang + Bidirectional Cross-Attention**.

## Cấu trúc thư mục
- `01_fetch_sabdab_and_parse.py`: Tải dữ liệu SAbDab + đọc bộ `bcell_conformational_benchmark/SARS-CoV-2-nAbs.zip`, tính nhãn tiếp xúc $\le 4.5\text{ \AA}$ và gắn nhãn CDR.
- `02_cluster_and_split.py`: Gom cụm kháng nguyên và kháng thể để chia 4 tập test chống rò rỉ (`test_unseen_antigen`, `test_unseen_antibody`, `test_both_unseen`, `test_time_split`).
- `03_extract_embeddings.py`: Trích xuất embedding `ESM-2` + `AbLang` ở `float16` trên GPU Kaggle, lưu vào `embeddings.h5`.
- `model.py`: Kiến trúc `AntibodyAntigenCoPredictor` (Bidirectional Cross-Attention + Focal Loss).
- `04_train.py`: Huấn luyện mixed-precision trên GPU.
- `05_evaluate_and_ablate.py`: Đánh giá `AUROC`, `AUPRC`, `MCC`, `F1` và chạy ablation (`--no_cross_attn`).
- `06_case_study_sarscov2.py`: Trực quan hóa case study các kháng thể trung hòa gắn lên SARS-CoV-2 Spike RBD.

## Chạy nhanh trên Kaggle GPU
```bash
pip install -q biopython transformers h5py tqdm
python research_ab_epitope/01_fetch_sabdab_and_parse.py --max_sabdab 300
python research_ab_epitope/02_cluster_and_split.py
python research_ab_epitope/03_extract_embeddings.py --ag_model facebook/esm2_t12_35M_UR50D --ab_model ablang
python research_ab_epitope/04_train.py --epochs 20 --batch_size 4
python research_ab_epitope/05_evaluate_and_ablate.py
python research_ab_epitope/06_case_study_sarscov2.py
```
