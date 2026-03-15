<div align="center">

# TMR: Text-to-Motion Retrieval
## Using Contrastive 3D Human Motion Synthesis

</div>


# Description
This codebase is a modified version from [TMR](https://github.com/Mathux/TMR) to calculate text-motion consistency rewards on SMPL characters and also for evaluation on G1 and H1 robots for [PhysMoDPO](https://github.com/Mael-zys/PhysMoDPO) project.

1. For running PhysMoDPO project, only need to download and setup the pretrained models according to [Installation for PhysMoDPO project](#installation-for-physmodpo-project).
2. To retrain the corresponding TMR models, please refer to [Training TMR](#training-tmr) to preprocess training data and run the training script. 


# Installation for PhysMoDPO project

We use the same environment from [OmniControl](https://github.com/Mael-zys/PhysMoDPO/OmniControl) in PhysMoDPO project:
```bash
conda activate omnicontrol
```

## Text embedding

Obtain the text embedding
```bash
python -m prepare.text_embeddings data=humanml3d
python -m prepare.text_embeddings data=g1
python -m prepare.text_embeddings data=h1
```

## Pretrained models:

Download the [models](https://mbzuaiac-my.sharepoint.com/:u:/g/personal/yangsong_zhang_mbzuai_ac_ae/IQBsBYCZNvWYQLg0YCelxGXaAehYJ0WSQEnjDSXHr0AHvdU?e=nnhZt7) and put them in ``models`` folder, such as ``models/tmr_humanml3d_guoh3dfeats``.



# Training TMR

For SMPL character, we directly use the original pretrained TMR model for evaluation by converting SMPL motion to HumanML3D format. Please refer to the original TMR repo for detailed training instruction. Here we provide the detailed data preprocessing and training scripts for G1 and H1 format data.

## G1 format model
Download the [retargeted G1 formate AMASS data](https://mbzuaiac-my.sharepoint.com/:u:/g/personal/yangsong_zhang_mbzuai_ac_ae/IQCaMKE4nNS1S7Tt6DJxj_nzAeNjxjdSqWutVzzVJJlAB7k?e=vfdY4M) and put them in ``datasets/motions/g1_proto`` folder. The detailed retargeting code can be found in [ProtoMotions](https://github.com/NVlabs/ProtoMotions/tree/main).

Run the data preprocessing and training scripts:
```bash
python -m prepare.text_embeddings data=g1
bash train_eval_tmr_g1_guo.sh
```

## H1 format model

Download the [retargeted H1 formate AMASS data](https://mbzuaiac-my.sharepoint.com/:u:/g/personal/yangsong_zhang_mbzuai_ac_ae/IQAtBSrltuQqQIqKnbsj_OR6ARiJndeeEJryIkLAyeVDP_o?e=ixcZCK) based on [human2humanoid](https://github.com/LeCAR-Lab/human2humanoid) and put it in ``datasets/motion/h1/amass_phc_filtered_h1_gt_body_pos.joblib``.

Run the data preprocessing and training scripts:
```bash
python -m prepare.text_embeddings data=h1
bash train_eval_tmr_h1_guo.sh
```

# References
This project repository builds upon [TMR](https://github.com/Mathux/TMR).