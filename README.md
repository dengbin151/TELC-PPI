<div style="text-align: center;">
  <h1>Topology-Enhanced and Label Correlation-Aware Model for Protein-Protein Interaction Prediction</h1>
</div>


## Introduction

<div align="center">
  <img src="figs/framework.svg" alt="framework" width="80%"/>
  <p><b></b>framework</p>
</div>

Protein-Protein Interactions (PPIs) prediction is crucial for understanding cellular functions and disease mechanisms. Existing deep learning–based methods primarily rely on direct interaction within the PPI network to update protein representations. 

However, (1) such networks overlook the potential associations between functionally similar proteins, limiting the smoothing capability of Graph Neural Networks (GNNs) in learning representations for similar nodes. (2) Additionally, most approaches fail to adequately model the latent dependencies among interaction types (edge labels), which hinders their performance in PPI prediction tasks. 

To address these limitations, we propose **TELC-PPI**, a topology-enhanced and label correlation-aware model for protein-protein interactions prediction. Specifically, TELC-PPI first identifies similar proteins by leveraging both the topological information of the PPI network and the label distributions of nodes, constructing similarity edges. Then, it incorporates label co-occurrence statistics into the learning of label embeddings. Experimental results on multiple datasets and under various data split settings demonstrate that TELC-PPI significantly outperforms existing methods, validating the effectiveness of our model design.

## Dependencies

```
conda env create -f environment.yml
conda activate TELC-PPI
```

## Usage

```
python \src\train.py --dataset SHS27k --split_mode random
```

The available datasets are SHS27k, SHS148k, and STRING, while the data splitting modes include random, dfs, and bfs.

## Acknowlegdements
Part of code borrow from [MAPE-PPI](https://github.com/LirongWu/MAPE-PPI). Thanks for their excellent work!
