# GRAFT
#### Source code and detailed tutorials for "GRAFT: Graph-guided Raster Alignment with Flexible Transformations for Spatial Omics Slice Registration"

####  Zengfa Dou, Yu Wang, Xiaoke Ma

Here, we present GRAFT, a landmark-free, graph-guided raster alignment framework with flexible transformations for spatial omics slice registration. GRAFT represents each slice as an attributed spatial graph and learns cell embeddings that integrate molecular profiles with local spatial context. These graph-derived representations are subsequently rasterized into multi-channel spatial tensors, enabling large spatial datasets to be processed using an efficient grid-based formulation. GRAFT first performs feature-guided coherent point drift-based coarse registration to estimate a global coarse transformation from embedding-consistent correspondence candidates while accommodating outliers and incomplete tissue overlap. It then applies overlap-aware, LDDMM-inspired non-rigid refinement to correct residual local tissue deformation and suppress unreliable distortions in weakly matched or non-overlapping regions.

![GRAFT workflow](docs/framework.png)
