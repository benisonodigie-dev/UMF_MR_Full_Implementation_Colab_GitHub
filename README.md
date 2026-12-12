# UMF-MR: Unified Multimodal Framework for Multi-Round Understanding and Generation

Reference PyTorch implementation of **UMF-MR** (Odigie & Konyeha, University of Benin).

## Files Included
- `umf_mr_architecture.py`: Hierarchical Cross-Modal Q-Former (`K=64` global, `M=32` local), Slot-Routed Episodic Memory Bank (`L_mem=128`, Eq. 1), Multi-Round Contrastive Entity Alignment (`MR-CEA`, Eq. 3), GIoU BoxHead, Memory-Conditioned Rectified Flow DiT-XL/2 Head (Eq. 2), and `MR-Guard` closed-loop safety gate (Eq. 5).
- `dataset_pipeline.py`: Leakage-free MS COCO `val2017` vs. `train2017` image-ID isolation, RefCOCOg deduplication, deterministic state-machine MR-Bench episode synthesis (Appendix A), and PyTorch `DataLoader`.
- `train_and_eval_protocol.py`: Three-stage progressive curriculum (`Stages 1–3`, Eq. 4) and `Algorithm 1` closed-loop multi-turn inference runtime with memory-freeze rollback.
- `run_uci_sanity_check.py`: Reproducible 8-turn entity-tracking stress test on the stratified `N=500` UCI Optical Handwritten Digits dataset (Table IV).
- `UMF_MR_Colab_Pipeline.ipynb`: Ready-to-run Google Colab notebook.

## Quickstart (GitHub & Google Colab)
1. Push this directory to your GitHub repository (`git init && git add . && git commit -m "Add UMF-MR full implementation"`).
2. Open Google Colab (`https://colab.research.google.com/`), select **File → Open notebook → GitHub**, paste your repository URL, and open `UMF_MR_Colab_Pipeline.ipynb` (or upload `UMF_MR_Colab_Pipeline.ipynb` directly to Colab).
3. Run locally via:
   ```bash
   pip install torch torchvision transformers datasets pycocotools scikit-learn
   python train_and_eval_protocol.py
   python run_uci_sanity_check.py
   ```
