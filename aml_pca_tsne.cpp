// AML 資料降維：PCA 與 t-SNE（C++ 對照版，不使用外部函式庫）
// 李翊誠 U11411033
//
// 輸入：data.csv（1849 x 1000）、label.csv（每行一個細胞類型）
//       在 MATLAB 用下面兩行從 AML.mat 轉出：
//         load('AML.mat'); writematrix(data, 'data.csv'); writecell(label, 'label.csv')
// 輸出：results_cpp.txt、pca_score.csv（前 3 個 PC）、tsne.csv
// 編譯：g++ -O2 -std=c++17 aml_pca_tsne.cpp -o aml_pca_tsne

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>
using namespace std;

// 用一維 vector 存矩陣，A(i,j) 是第 i 個 row、第 j 個 column（從 0 開始）
struct Mat {
    int r = 0, c = 0;
    vector<double> a;
    Mat() {}
    Mat(int r_, int c_) : r(r_), c(c_), a((size_t)r_ * c_, 0.0) {}
    double& operator()(int i, int j) { return a[(size_t)i * c + j]; }
    double operator()(int i, int j) const { return a[(size_t)i * c + j]; }
};

// ---------- 讀檔 ----------
Mat readCSV(const string& name) {
    ifstream fin(name);
    if (!fin) { cerr << "找不到 " << name << endl; exit(1); }
    vector<double> v;
    string line;
    int rows = 0, cols = 0;
    while (getline(fin, line)) {
        if (line.empty()) continue;
        const char* p = line.c_str();
        char* end;
        int cnt = 0;
        while (*p) {
            v.push_back(strtod(p, &end));
            cnt++;
            p = (*end == ',') ? end + 1 : end;
            if (end == p && *p) p++;            // 跳過換行等其他字元
        }
        if (rows == 0) cols = cnt;
        rows++;
    }
    Mat X(rows, cols);
    X.a = v;
    return X;
}

vector<string> readLabels(const string& name) {
    ifstream fin(name);
    if (!fin) { cerr << "找不到 " << name << endl; exit(1); }
    vector<string> lab;
    string s;
    while (getline(fin, s)) {
        while (!s.empty() && (s.back() == '\r' || s.back() == ' ')) s.pop_back();
        if (!s.empty()) lab.push_back(s);
    }
    return lab;
}

// ---------- 先講一下為什麼做特徵分解就等於在做 PCA ----------
// PCA 想找的東西其實就是「資料投影上去之後，變異數最大的那個方向」。
// 資料先中心化(每個基因減掉自己的平均)，然後隨便取一個單位向量 v，
// 資料投影到 v 上面的變異數會是 v'Cv，C 就是共變異數矩陣。
// 所以問題就變成：在 v'v = 1 的條件下，怎麼讓 v'Cv 最大？
// 這個用 Lagrange 乘數法去解，最後會得到 Cv = lambda * v，
// 也就是說 v 一定要是 C 的特徵向量，而且這時候的變異數剛好就是 lambda。
// 所以結論是：特徵值最大的那個特徵向量 = 變異數最大的方向 = PC1，
//             第二大的就是 PC2，後面以此類推。
// (C 是對稱矩陣，所以特徵向量會互相垂直，這也是為什麼每個 PC 都互相垂直)
// 然後第 k 個主成分的解釋變異比例，就是 lambda_k 除以全部 lambda 加起來。
//
// ---------- 對稱矩陣的特徵分解：Jacobi 旋轉法 ----------
// 這個方法要做的事情很單純，就是想辦法把對稱矩陣 A 變成對角矩陣，
// 變成對角矩陣之後，對角線上面的數字就是特徵值了。
// 做法是每次挑一對 (p, q)，在 p-q 這個平面上轉一個角度，
// 角度要挑得剛剛好，讓 A(p,q) 那一格變成 0。
// 因為旋轉是正交變換，所以特徵值不會跑掉(只是換一組座標軸來看同一個矩陣而已)。
// 每轉一次，非對角線元素的平方和就會少掉 2 * A(p,q)^2。
// 不過這邊有一個要注意的地方：前面已經轉成 0 的格子，
// 有可能會被後面的旋轉又弄回不是 0，但是會越來越小，
// 所以才需要把所有的 (p, q) 掃過一輪又一輪(一輪叫做一個 sweep)，
// 一直做到非對角線的地方都差不多是 0 為止。
// 用到的公式：
//   theta = (A(q,q) - A(p,p)) / (2 * A(p,q))
//   t = sgn(theta) / (|theta| + sqrt(theta^2 + 1))   這個是旋轉角的 tan(取比較小的那個根，數值上比較穩)
//   c = 1 / sqrt(t^2 + 1)，s = t * c                 這兩個就是旋轉角的 cos 跟 sin
// 最後 A 的對角線就是特徵值；每一次的旋轉我都累積在 Vt 裡面，
// 所以 Vt 的第 k 個 row 就是對應的特徵向量。
// (Jacobi 法比較慢，1000 x 1000 要跑一下，但是它不用外部函式庫，而且比較好懂)
void jacobiEigen(Mat& A, vector<double>& eval, Mat& Vt) {
    int n = A.r;
    Vt = Mat(n, n);
    for (int i = 0; i < n; i++) Vt(i, i) = 1.0;

    for (int sweep = 0; sweep < 50; sweep++) {
        double off = 0.0, diag = 0.0;
        for (int i = 0; i < n; i++) {
            diag += A(i, i) * A(i, i);
            for (int j = i + 1; j < n; j++) off += A(i, j) * A(i, j);
        }
        if (off < 1e-22 * diag) break;          // 非對角線已經夠小

        for (int p = 0; p < n - 1; p++) {
            for (int q = p + 1; q < n; q++) {
                double apq = A(p, q);
                if (fabs(apq) < 1e-300) continue;
                double theta = (A(q, q) - A(p, p)) / (2.0 * apq);
                double t = (theta >= 0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
                double c = 1.0 / sqrt(t * t + 1.0);
                double s = t * c;

                for (int k = 0; k < n; k++) {
                    if (k == p || k == q) continue;
                    double akp = A(p, k), akq = A(q, k);
                    double np_ = c * akp - s * akq;
                    double nq_ = s * akp + c * akq;
                    A(p, k) = np_;  A(k, p) = np_;
                    A(q, k) = nq_;  A(k, q) = nq_;
                }
                A(p, p) -= t * apq;
                A(q, q) += t * apq;
                A(p, q) = 0.0;
                A(q, p) = 0.0;

                for (int k = 0; k < n; k++) {
                    double vp = Vt(p, k), vq = Vt(q, k);
                    Vt(p, k) = c * vp - s * vq;
                    Vt(q, k) = s * vp + c * vq;
                }
            }
        }
    }
    eval.resize(n);
    for (int i = 0; i < n; i++) eval[i] = A(i, i);
}

// ---------- t-SNE（exact 版本，直接算所有點對）----------
// X：n x d 的輸入（這裡是前 50 個 PC 的分數），回傳 n x 2 的座標
Mat tsne(const Mat& X, double perplexity, unsigned seed, double& klOut) {
    int n = X.r, d = X.c;

    // 1. 高維空間的距離平方
    Mat D(n, n);
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++) {
            double s = 0.0;
            for (int k = 0; k < d; k++) {
                double diff = X(i, k) - X(j, k);
                s += diff * diff;
            }
            D(i, j) = s;
            D(j, i) = s;
        }

    // ---------- 這裡的 beta 到底是什麼 ----------
    // t-SNE 在高維空間裡面，是用常態分佈來定義「j 是 i 的鄰居的機率」：
    //   p(j|i) 正比於 exp(-beta_i * d_ij^2)
    // 其中 beta_i = 1 / (2 * sigma_i^2)，sigma_i 就是以第 i 個點為中心的那個常態分佈的寬度。
    // 所以 beta 越大，sigma 就越小，鐘形就越窄，變成只有很近很近的點才會被當成鄰居。
    // 這邊比較特別的是每個點都有自己的 beta，不是大家共用一個。
    // (我的理解是：資料很密的地方鄰居都很近，sigma 要小一點；
    //  資料很稀疏的地方 sigma 就要大一點，不然會找不到鄰居)
    //
    // 那 beta 要怎麼決定呢？就是靠 perplexity。
    // 我們要求每個點的鄰居機率分佈的 entropy H 要等於 log(perplexity)。
    // 因為 exp(H) 差不多可以看成「有效的鄰居個數」，
    // 所以 perplexity = 30 的意思大概就是每個點會去考慮 30 個左右的鄰居。
    // H 的算法是這樣：先令 S = sum_j exp(-beta * d_j^2)，
    //   H = log(S) + beta * sum_j( d_j^2 * exp(-beta * d_j^2) ) / S
    //
    // 為什麼要用二分法：因為 H 沒有辦法直接反過來解出 beta，
    // 但是 H 會隨著 beta 變大而變小(是單調的)，所以可以用二分法慢慢逼近。
    // H 太大(鄰居太多)就把 beta 調大，H 太小就把 beta 調小。
    // lo 跟 hi 分別是 beta 的下界和上界，-1 代表還沒找到；
    // 還沒找到的時候就先用乘 2 或除以 2 往外面找，等兩邊都有了再取中點。
    //
    // 2. 對每個點用二分法找 beta = 1/(2 sigma^2)，使條件機率的 entropy = log(perplexity)
    Mat P(n, n);
    double logU = log(perplexity);
    for (int i = 0; i < n; i++) {
        double beta = 1.0, lo = -1.0, hi = -1.0;
        for (int it = 0; it < 60; it++) {
            double sumP = 0.0, sumDP = 0.0;
            for (int j = 0; j < n; j++) {
                if (j == i) continue;
                double pj = exp(-D(i, j) * beta);
                P(i, j) = pj;
                sumP += pj;
                sumDP += D(i, j) * pj;
            }
            if (sumP < 1e-300) sumP = 1e-300;
            double H = log(sumP) + beta * sumDP / sumP;
            for (int j = 0; j < n; j++) P(i, j) /= sumP;
            P(i, i) = 0.0;

            double diff = H - logU;
            if (fabs(diff) < 1e-5) break;
            if (diff > 0) {                     // entropy 太大 → sigma 太大 → beta 要變大
                lo = beta;
                beta = (hi < 0) ? beta * 2.0 : (beta + hi) / 2.0;
            } else {
                hi = beta;
                beta = (lo < 0) ? beta / 2.0 : (beta + lo) / 2.0;
            }
        }
    }

    // 3. 對稱化：p_ij = (p_j|i + p_i|j) / (2n)
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++) {
            double v = (P(i, j) + P(j, i)) / (2.0 * n);
            if (v < 1e-12) v = 1e-12;
            P(i, j) = v;
            P(j, i) = v;
        }

    // ---------- 梯度下降這邊用了三個方法，分別說明 ----------
    // 先看梯度長什麼樣子：
    //   dC/dy_i = 4 * sum_j (p_ij - q_ij) * (y_i - y_j) / (1 + |y_i - y_j|^2)
    // 可以把它想成兩種力：
    //   p_ij > q_ij：這兩個點在高維很近，可是在低維還不夠近 → 吸引力，把它們拉近一點
    //   p_ij < q_ij：這兩個點在低維靠太近了 → 排斥力，把它們推開
    //
    // 1. early exaggeration：前 100 次迭代先把 p_ij 全部乘以 4。
    //    因為 q 全部加起來是 1，但是放大之後的 p 加起來是 4，
    //    所以這段時間吸引力會比排斥力大很多，
    //    本來是鄰居的點會很快縮成一團一團的，團跟團中間會空出很多位置。
    //    有空位之後，一整團的點才有空間可以搬來搬去，比較容易排出好的整體位置
    //    (不然一開始大家就擠在一起卡住了)。100 次之後就改回 1，回到真正的目標函數。
    //
    // 2. momentum：這一步 = momentum * 上一步 - eta * gain * 梯度。
    //    意思就是會保留一部分上一步的方向，有點像球滾下山坡會有慣性的感覺。
    //    好處是方向一直一樣的時候會越走越快，遇到小凹洞也比較衝得過去。
    //    前 250 次用 0.5，之後才用 0.8，
    //    因為一開始位置變動很大，慣性太強的話很容易衝過頭。
    //
    // 3. gain：每個點的每個座標都有自己的 gain，可以想成各自的學習率倍數。
    //    這邊的正負號很容易搞混，所以寫清楚一點：
    //    這一步要走的方向是 -grad，而 inc 是上一步走的量。
    //    grad 和 inc 同號 → 代表這一步要往回走(在來回震盪) → gain * 0.8，步伐縮小
    //    grad 和 inc 異號 → 代表方向跟上一步一樣         → gain + 0.2，步伐加大
    //
    // 另外每次迭代的最後都會把 Y 的平均減掉，
    // 因為目標函數其實只跟點和點的相對位置有關，整張圖平移不會影響結果，
    // 減掉平均只是為了不要讓整張圖慢慢漂走。
    //
    // 4. 梯度下降
    mt19937 gen(seed);
    normal_distribution<double> rnd(0.0, 1e-4);
    Mat Y(n, 2), inc(n, 2), gain(n, 2), grad(n, 2), num(n, n);
    for (double& v : Y.a) v = rnd(gen);
    for (double& v : gain.a) v = 1.0;

    const int maxIter = 1000;
    const double eta = 500.0;
    double sumQ = 1.0;
    for (int iter = 0; iter < maxIter; iter++) {
        double exag = (iter < 100) ? 4.0 : 1.0;        // early exaggeration
        double momentum = (iter < 250) ? 0.5 : 0.8;

        // 低維空間用 t 分佈：q_ij 正比於 1 / (1 + |y_i - y_j|^2)
        sumQ = 0.0;
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++) {
                double dx = Y(i, 0) - Y(j, 0), dy = Y(i, 1) - Y(j, 1);
                double v = 1.0 / (1.0 + dx * dx + dy * dy);
                num(i, j) = v;
                num(j, i) = v;
                sumQ += 2.0 * v;
            }

        // 梯度：dC/dy_i = 4 * sum_j (p_ij - q_ij) * num_ij * (y_i - y_j)
        fill(grad.a.begin(), grad.a.end(), 0.0);
        for (int i = 0; i < n; i++) {
            double gx = 0.0, gy = 0.0;
            for (int j = 0; j < n; j++) {
                if (j == i) continue;
                double w = (exag * P(i, j) - num(i, j) / sumQ) * num(i, j);
                gx += w * (Y(i, 0) - Y(j, 0));
                gy += w * (Y(i, 1) - Y(j, 1));
            }
            grad(i, 0) = 4.0 * gx;
            grad(i, 1) = 4.0 * gy;
        }

        // 更新：每個座標有自己的 gain，方向一直相同就加大步伐
        double mean0 = 0.0, mean1 = 0.0;
        for (int i = 0; i < n; i++)
            for (int k = 0; k < 2; k++) {
                bool sameSign = (grad(i, k) > 0) == (inc(i, k) > 0);
                gain(i, k) = sameSign ? gain(i, k) * 0.8 : gain(i, k) + 0.2;
                if (gain(i, k) < 0.01) gain(i, k) = 0.01;
                inc(i, k) = momentum * inc(i, k) - eta * gain(i, k) * grad(i, k);
                Y(i, k) += inc(i, k);
                (k == 0 ? mean0 : mean1) += Y(i, k);
            }
        mean0 /= n;
        mean1 /= n;
        for (int i = 0; i < n; i++) { Y(i, 0) -= mean0; Y(i, 1) -= mean1; }
    }

    // KL divergence = sum p_ij * log(p_ij / q_ij)
    sumQ = 0.0;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            if (j == i) continue;
            double dx = Y(i, 0) - Y(j, 0), dy = Y(i, 1) - Y(j, 1);
            num(i, j) = 1.0 / (1.0 + dx * dx + dy * dy);
            sumQ += num(i, j);
        }
    double kl = 0.0;
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            if (j == i) continue;
            double q = max(num(i, j) / sumQ, 1e-12);
            kl += P(i, j) * log(P(i, j) / q);
        }
    klOut = kl;
    return Y;
}

// ---------- 2 維結果的評估 ----------
double dist2D(const Mat& Z, int i, int j) {
    double dx = Z(i, 0) - Z(j, 0), dy = Z(i, 1) - Z(j, 1);
    return sqrt(dx * dx + dy * dy);
}

// silhouette：s = (b - a) / max(a, b)，用真實的細胞類型當分群
vector<double> silhouette(const Mat& Z, const vector<int>& g, int K) {
    int n = Z.r;
    vector<int> cnt(K, 0);
    for (int x : g) cnt[x]++;
    vector<double> s(n, 0.0);
    for (int i = 0; i < n; i++) {
        vector<double> sum(K, 0.0);
        for (int j = 0; j < n; j++)
            if (j != i) sum[g[j]] += dist2D(Z, i, j);
        if (cnt[g[i]] <= 1) continue;
        double a = sum[g[i]] / (cnt[g[i]] - 1);
        double b = 1e300;
        for (int k = 0; k < K; k++)
            if (k != g[i] && cnt[k] > 0) b = min(b, sum[k] / cnt[k]);
        s[i] = (b - a) / max(a, b);
    }
    return s;
}

// kNN + 5-fold 交叉驗證（每一類各自平均分到 5 個 fold）
double knnAccuracy(const Mat& Z, const vector<int>& g, int K, int kNeighbors, unsigned seed) {
    int n = Z.r;
    const int folds = 5;
    mt19937 gen(seed);
    vector<int> fold(n);
    for (int k = 0; k < K; k++) {
        vector<int> idx;
        for (int i = 0; i < n; i++)
            if (g[i] == k) idx.push_back(i);
        shuffle(idx.begin(), idx.end(), gen);
        for (size_t t = 0; t < idx.size(); t++) fold[idx[t]] = t % folds;
    }

    int correct = 0;
    vector<pair<double, int>> cand;
    for (int i = 0; i < n; i++) {
        cand.clear();
        for (int j = 0; j < n; j++)
            if (fold[j] != fold[i]) cand.push_back({dist2D(Z, i, j), g[j]});
        partial_sort(cand.begin(), cand.begin() + kNeighbors, cand.end());
        vector<int> vote(K, 0);
        for (int t = 0; t < kNeighbors; t++) vote[cand[t].second]++;
        int pred = max_element(vote.begin(), vote.end()) - vote.begin();
        if (pred == g[i]) correct++;
    }
    return (double)correct / n;
}

void writeCSV(const string& name, const Mat& M, int cols) {
    FILE* f = fopen(name.c_str(), "w");
    for (int i = 0; i < M.r; i++) {
        for (int j = 0; j < cols; j++) fprintf(f, j ? ",%.10g" : "%.10g", M(i, j));
        fprintf(f, "\n");
    }
    fclose(f);
}

int main() {
    // 1. 讀資料
    Mat X = readCSV("data.csv");
    vector<string> label = readLabels("label.csv");
    int n = X.r, p = X.c;
    if ((int)label.size() != n) { cerr << "data 和 label 的筆數不同" << endl; return 1; }

    vector<string> types = label;                  // 類型名稱，排序後去掉重複
    sort(types.begin(), types.end());
    types.erase(unique(types.begin(), types.end()), types.end());
    int K = types.size();
    vector<int> g(n);
    for (int i = 0; i < n; i++)
        g[i] = lower_bound(types.begin(), types.end(), label[i]) - types.begin();

    FILE* out = fopen("results_cpp.txt", "w");
    fprintf(out, "資料大小：%d 個細胞 x %d 個基因\n", n, p);
    for (int k = 0; k < K; k++)
        fprintf(out, "  %-10s %4d\n", types[k].c_str(), (int)count(g.begin(), g.end(), k));

    // 2. PCA：中心化 → 共變異數矩陣 → 特徵分解
    for (int j = 0; j < p; j++) {
        double m = 0.0;
        for (int i = 0; i < n; i++) m += X(i, j);
        m /= n;
        for (int i = 0; i < n; i++) X(i, j) -= m;
    }
    Mat C(p, p);                                   // C = Xc' * Xc / (n - 1)
    for (int i = 0; i < n; i++)
        for (int a = 0; a < p; a++) {
            double xa = X(i, a);
            for (int b = a; b < p; b++) C(a, b) += xa * X(i, b);
        }
    for (int a = 0; a < p; a++)
        for (int b = a; b < p; b++) {
            C(a, b) /= (n - 1);
            C(b, a) = C(a, b);
        }

    cerr << "特徵分解中（1000 x 1000，大約需要一分鐘）..." << endl;
    vector<double> eval;
    Mat Vt;
    jacobiEigen(C, eval, Vt);

    vector<int> order(p);                          // 特徵值由大到小排序
    iota(order.begin(), order.end(), 0);
    sort(order.begin(), order.end(), [&](int a, int b) { return eval[a] > eval[b]; });
    double total = accumulate(eval.begin(), eval.end(), 0.0);
    vector<double> explained(p), cumExp(p);
    for (int k = 0; k < p; k++) {
        explained[k] = 100.0 * eval[order[k]] / total;
        cumExp[k] = explained[k] + (k ? cumExp[k - 1] : 0.0);
    }

    const int nPC = 50;                            // score = Xc * V，只算前 50 個 PC
    Mat score(n, nPC);
    for (int i = 0; i < n; i++)
        for (int k = 0; k < nPC; k++) {
            double s = 0.0;
            for (int j = 0; j < p; j++) s += X(i, j) * Vt(order[k], j);
            score(i, k) = s;
        }

    auto firstReach = [&](double t) {
        return int(lower_bound(cumExp.begin(), cumExp.end(), t) - cumExp.begin()) + 1;
    };
    fprintf(out, "\n[PCA]\nPC1 ~ PC5 解釋變異 (%%)：");
    for (int k = 0; k < 5; k++) fprintf(out, "%.2f  ", explained[k]);
    fprintf(out, "\n前 2 個 PC 累積：%.2f %%\n", cumExp[1]);
    fprintf(out, "前 50 個 PC 累積：%.2f %%\n", cumExp[49]);
    fprintf(out, "累積到 50%% / 80%% / 90%% 需要的 PC 數：%d / %d / %d\n",
            firstReach(50), firstReach(80), firstReach(90));
    writeCSV("pca_score.csv", score, 3);

    // 3. t-SNE（輸入是前 50 個 PC 的分數）
    cerr << "t-SNE 中..." << endl;
    double kl;
    Mat Y = tsne(score, 30.0, 1, kl);
    fprintf(out, "\n[t-SNE]\nPerplexity = 30, 輸入 = 前 50 個 PC, KL divergence = %.4f\n", kl);
    writeCSV("tsne.csv", Y, 2);

    // 4. 比較
    Mat P2(n, 2);
    for (int i = 0; i < n; i++) { P2(i, 0) = score(i, 0); P2(i, 1) = score(i, 1); }
    vector<double> silP = silhouette(P2, g, K), silT = silhouette(Y, g, K);
    double accP = knnAccuracy(P2, g, K, 10, 1), accT = knnAccuracy(Y, g, K, 10, 1);
    auto meanOf = [&](const vector<double>& s, int k) {      // k = -1 表示全部
        double sum = 0.0;
        int cnt = 0;
        for (int i = 0; i < n; i++)
            if (k < 0 || g[i] == k) { sum += s[i]; cnt++; }
        return sum / cnt;
    };

    fprintf(out, "\n[比較：2 維結果]\n%-8s %12s %14s\n", "方法", "silhouette", "kNN 準確率");
    fprintf(out, "%-8s %12.4f %13.2f%%\n", "PCA", meanOf(silP, -1), 100 * accP);
    fprintf(out, "%-8s %12.4f %13.2f%%\n", "t-SNE", meanOf(silT, -1), 100 * accT);
    fprintf(out, "\n[各類型的平均 silhouette]\n%-10s %8s %8s\n", "類型", "PCA", "t-SNE");
    for (int k = 0; k < K; k++)
        fprintf(out, "%-10s %8.4f %8.4f\n", types[k].c_str(), meanOf(silP, k), meanOf(silT, k));
    fclose(out);

    cerr << "完成，結果寫在 results_cpp.txt" << endl;
    return 0;
}
