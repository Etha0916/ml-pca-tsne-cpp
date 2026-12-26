# AML 資料降維：PCA 與 t-SNE（C++ 對照版）

MATLAB 程式設計期末報告的 C++ 對照程式，不使用外部函式庫。

- PCA：共變異數矩陣的 Jacobi 特徵分解
- t-SNE：直接計算所有點對的 exact 版本（perplexity = 30，輸入為前 50 個主成分）
- 評估：silhouette 值、kNN（k = 10）5-fold 交叉驗證準確率

## 檔案

| 檔案 | 內容 |
|---|---|
| `aml_pca_tsne.cpp` | 程式 |
| `results_cpp.txt` | 程式的輸出 |

## 使用方式

資料檔 `AML.mat` 是課程提供的，沒有放在這裡。先在 MATLAB 把它轉成 CSV：

```matlab
load('AML.mat'); writematrix(data, 'data.csv'); writecell(label, 'label.csv')
```

把 `data.csv`、`label.csv` 和程式放在同一個資料夾，然後編譯、執行：

```
g++ -O2 -std=c++17 aml_pca_tsne.cpp -o aml_pca_tsne
./aml_pca_tsne
```

執行後會產生 `results_cpp.txt`、`pca_score.csv`（前 3 個主成分的分數）和 `tsne.csv`。

## 和 MATLAB 的比較

PCA 的結果（各主成分的解釋變異、累積到 50%、80%、90% 所需的主成分數、PCA 2 維結果的 silhouette 值）與 MATLAB 的 `pca` 一致。

t-SNE 因為演算法（MATLAB 的 `tsne` 預設為 Barnes-Hut 近似）和亂數起始值不同，數值不會和 MATLAB 相同。
