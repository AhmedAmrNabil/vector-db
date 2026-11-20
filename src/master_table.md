# Master Benchmark Evaluation Table

**Metric:** $\text{Score} = 10 \log_{10}(\text{Cost})$  
$$\text{Cost} = \text{bytes\_read} + 100 \times \left(\frac{\text{dist\_bytes}}{256}\right)$$

| Trial Architecture | 75% Target | 80% Target | 85% Target | 90% Target | 95% Target | 98% Target | 99% Target | Mean Score (dB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **2-Level Hierarchical IVF ($K_1=64, K_2=32$) [5M]** | 72.69 dB | 72.69 dB | 75.63 dB | 77.35 dB | 80.29 dB | *80.29 dB* | *80.29 dB* | **77.03 dB** |
| **1-Level Flat IVF ($K=2048$, Float32) [5M]** | 67.38 dB | 67.38 dB | 69.94 dB | 72.69 dB | 77.26 dB | *81.39 dB* | *81.39 dB* | **73.92 dB** |
| **1-Level Flat IVF ($K=4096$, Float32) [5M]** | 66.17 dB | 68.14 dB | 68.14 dB | 70.43 dB | 74.69 dB | *81.34 dB* | *81.34 dB* | **72.89 dB** |
| **1-Level Flat IVF ($K=8192$, Float32) [5M]** | 67.59 dB | 67.59 dB | 69.09 dB | 71.13 dB | 73.45 dB | 77.76 dB | 81.31 dB | **72.56 dB** |
| **1-Level Flat IVF ($K=16384$, Float32) [5M]** | 69.47 dB | 69.47 dB | 69.47 dB | 70.58 dB | 74.03 dB | 77.99 dB | 79.78 dB | **72.97 dB** |
| **SQ8 Pure / No Rerank ($K=8192$) [5M]** | 65.70 dB | 66.37 dB | 67.47 dB | 70.98 dB | *75.70 dB* | *75.70 dB* | *75.70 dB* | **71.09 dB** |
| **SQ8 + Rerank-50 ($K=8192$, Float32 Centroids) [5M]** | 65.73 dB | 65.73 dB | 66.39 dB | 67.49 dB | 69.02 dB | 72.47 dB | 75.70 dB | **68.93 dB** |
| **SQ8 Pure / No Rerank ($K=16384$) [5M]** | 68.30 dB | 68.30 dB | 69.37 dB | 71.25 dB | *76.02 dB* | *76.02 dB* | *76.02 dB* | **72.18 dB** |
| **SQ8 + Rerank-50 ($K=16384$, Float32 Centroids) [5M]** | 68.31 dB | 68.31 dB | 68.31 dB | 68.72 dB | 70.42 dB | 73.17 dB | 74.63 dB | **70.27 dB** |
| **SQ8 (`c8` int8 Centroids) + Rerank-50 ($K=8192$) [5M]** | 61.90 dB | 61.90 dB | 63.35 dB | 65.34 dB | 67.63 dB | 71.91 dB | 75.44 dB | **66.78 dB** |
| **SQ8 (`c8` int8 Centroids) + Rerank-50 ($K=16384$) [20M]** | 66.66 dB | 66.66 dB | 66.66 dB | 66.66 dB | 70.93 dB | 74.99 dB | 77.90 dB | **70.06 dB** |
| **SQ8 Multi-Assignment (`c8`) + Rerank-50 ($K=8192$) [5M]** | 62.17 dB | 62.17 dB | 62.17 dB | 63.72 dB | 68.16 dB | 72.48 dB | 76.01 dB | **66.70 dB** |

*\* Italicized scores denote the architecture reached a recall ceiling below that target; the cost at maximum probe was recorded.*
