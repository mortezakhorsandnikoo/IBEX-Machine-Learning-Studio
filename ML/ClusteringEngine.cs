using System;
using System.Collections.Generic;
using System.Linq;
using MathNet.Numerics.LinearAlgebra;

namespace ArchiAI.ML
{
    public enum ClustererType { KMeans = 0, DBSCAN = 1, Hierarchical = 2, Fuzzy = 3, KMedoids = 4, KModes = 5 }

    // K-Means starting centers: k-means++ (scikit-learn's default, greedy variant) or k random rows.
    public enum KMeansInit { KMeansPlusPlus = 0, Random = 1 }

    // K-Medoids solver: PAM (BUILD + SWAP, Kaufman & Rousseeuw) or the faster alternate / Voronoi iteration.
    public enum KMedoidsMethod { Pam = 0, Alternate = 1 }

    public enum ClusterMetric { Euclidean = 0, Manhattan = 1 }

    // K-Modes starting modes (same names as the Python kmodes package): Cao (density, deterministic), Huang or random rows.
    public enum KModesInit { Cao = 0, Huang = 1, Random = 2 }

    public class ClusterResult
    {
        public ClustererType Type { get; set; }
        public int[] Labels { get; set; }          // cluster id per row (-1 = noise, DBSCAN)
        public int NumClusters { get; set; }
        public double Silhouette { get; set; }
        // Davies–Bouldin (lower = better) and Calinski–Harabasz (higher = better) in the clustering space;
        // NaN for K-Modes or fewer than two clusters.
        public double DaviesBouldin { get; set; } = double.NaN;
        public double CalinskiHarabasz { get; set; } = double.NaN;
        public int[] ClusterSizes { get; set; }
        public double[][] Proj2D { get; set; }      // n x 2 (PC1, PC2) for the scatter
        public string[] FeatureNames { get; set; }
        public string Info { get; set; }

        public double[] Means { get; set; }
        public double[] Stds { get; set; }
        public double[][] Centroids { get; set; }   // centers (KMeans/Fuzzy) or medoid rows (KMedoids) in the clustering space; null otherwise
        public double[][] StdX { get; set; }        // standardized training rows (for 1-NN assign)

        // Objective of the final fit: WCSS (K-Means), total distance to medoids (K-Medoids), total mismatches (K-Modes).
        public double Cost { get; set; }
        public ClusterMetric Metric { get; set; } = ClusterMetric.Euclidean;   // distance used by Assign
        public int[] MedoidRows { get; set; }       // K-Medoids: row index of each medoid

        // K-Modes (categorical): the columns used and the mode (most frequent value) of each column per cluster.
        public string[] CategoryColumns { get; set; }
        public string[][] Modes { get; set; }

        // Nearest mode by number of mismatching columns (simple matching dissimilarity). Ties go to the lower cluster.
        public int AssignCategorical(string[] values)
        {
            if (Modes == null || Modes.Length == 0) throw new InvalidOperationException("This result has no modes; run K-Modes first.");
            int best = 0, bd = int.MaxValue;
            for (int c = 0; c < Modes.Length; c++)
            {
                int d = 0;
                for (int j = 0; j < Modes[c].Length; j++)
                    if (!string.Equals(ClusteringEngine.CategoryKey(j < values.Length ? values[j] : null), Modes[c][j], StringComparison.Ordinal)) d++;
                if (d < bd) { bd = d; best = c; }
            }
            return best;
        }

        public int Assign(double[] rawX)
        {
            if (Modes != null) return AssignCategorical(rawX.Select(v => v.ToString("R", System.Globalization.CultureInfo.InvariantCulture)).ToArray());
            var x = new double[rawX.Length];
            for (int j = 0; j < rawX.Length; j++)
            {
                double s = (Stds == null || Stds[j] == 0) ? 1e-10 : Stds[j];
                x[j] = (rawX[j] - (Means == null ? 0 : Means[j])) / s;
            }
            if (Centroids != null && Centroids.Length > 0)
            {
                int best = 0; double bd = double.MaxValue;
                for (int c = 0; c < Centroids.Length; c++)
                {
                    double d = ClusteringEngine.Distance(x, Centroids[c], Metric);
                    if (d < bd) { bd = d; best = c; }
                }
                return best;
            }
            // 1-NN to a labeled training point (DBSCAN/Hierarchical)
            int bi = 0; double bb = double.MaxValue;
            for (int i = 0; i < StdX.Length; i++)
            {
                if (Labels[i] < 0) continue;
                double d = 0; for (int j = 0; j < x.Length; j++) { double e = x[j] - StdX[i][j]; d += e * e; }
                if (d < bb) { bb = d; bi = i; }
            }
            return Labels[bi];
        }
    }

    // Full agglomerative merge tree (SciPy-style): leaves are 0..N-1, merge i creates node N+i.
    // One point of the k diagnostics: cost (elbow; NaN for a dendrogram), silhouette (NaN when fewer
    // than two clusters) and the cluster label of every row for that k.
    public sealed record KScore(int K, double Cost, double Silhouette, int[] Labels);

    public class Dendrogram
    {
        public int N { get; set; }
        public string Linkage { get; set; }
        public int[] Left { get; set; }
        public int[] Right { get; set; }
        public double[] Height { get; set; }   // non-decreasing for single/average/complete linkage
        public int[] Size { get; set; }
        public int[] LeafOrder { get; set; }   // left-to-right leaf order for drawing

        // Number of clusters left when the tree is cut just above `height`.
        public int ClustersAtHeight(double height) => N - Height.Count(h => h <= height);

        // Cut height that leaves exactly k clusters (midway between the two relevant merges).
        public double CutHeight(int k)
        {
            k = Math.Max(1, Math.Min(k, N));
            int merges = N - k;                       // merges applied
            double below = merges > 0 ? Height[merges - 1] : 0;
            double above = merges < Height.Length ? Height[merges] : below + Math.Max(1e-9, below * 0.05);
            return (below + above) / 2;
        }

        // Cluster label per leaf after applying the first N-k merges.
        public int[] Cut(int k)
        {
            k = Math.Max(1, Math.Min(k, N));
            var parent = Enumerable.Range(0, 2 * N - 1).ToArray();
            int Find(int x) { while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; }
            for (int i = 0; i < N - k; i++) { parent[Find(Left[i])] = N + i; parent[Find(Right[i])] = N + i; }
            var ids = new Dictionary<int, int>();
            var labels = new int[N];
            foreach (int leaf in LeafOrder.Length == N ? LeafOrder : Enumerable.Range(0, N).ToArray())
            {
                int root = Find(leaf);
                if (!ids.TryGetValue(root, out int id)) ids[root] = id = ids.Count;
                labels[leaf] = id;
            }
            return labels;
        }
    }

    public class ClusteringEngine
    {
        public ClustererType Type { get; set; } = ClustererType.KMeans;
        public int K { get; set; } = 3;
        public int Iterations { get; set; } = 100;
        public double Eps { get; set; } = 0.5;
        public int MinPts { get; set; } = 5;
        public double Fuzziness { get; set; } = 2.0;
        public string Linkage { get; set; } = "average"; // "single" | "average" | "complete"
        public int Seed { get; set; } = 42;

        public KMeansInit Init { get; set; } = KMeansInit.KMeansPlusPlus;
        // Independent starts (scikit-learn n_init); the run with the lowest cost is kept. PAM and Cao are deterministic.
        public int NInit { get; set; } = 1;
        public KMedoidsMethod MedoidMethod { get; set; } = KMedoidsMethod.Pam;
        public ClusterMetric Metric { get; set; } = ClusterMetric.Euclidean;   // K-Medoids distance
        public KModesInit ModesInit { get; set; } = KModesInit.Cao;
        // K-Modes columns (names from MLDataset.AllHeaders or Headers). Null = DefaultCategoricalColumns.
        public string[] CategoricalColumns { get; set; }

        // PAM keeps the full n x n distance matrix (float), so it is limited like the dendrogram.
        public const int MaxPamRows = 5000;

        // Optional tree from BuildDendrogram on the same data/linkage, reused by Hierarchical runs.
        public Dendrogram Precomputed { get; set; }

        // Largest row count for the hierarchical tree (O(n^2) memory, O(n^3) time).
        public const int MaxHierarchicalRows = 2000;

        // z-score columns inside the engine. Off by default: distances use the data as prepared.
        public bool StandardizeFeatures { get; set; }

        // Column-wise (optional) standardization shared by training, the elbow curve and the dendrogram.
        // With enabled = false the rows are copied unchanged (mean 0, std 1).
        public static double[][] Standardize(MLDataset ds, out double[] mean, out double[] std, bool enabled = true)
        {
            int n = ds.RowCount, m = ds.ColCount;
            mean = new double[m]; std = Enumerable.Repeat(1.0, m).ToArray();
            for (int j = 0; enabled && j < m; j++)
            {
                double mu = 0; for (int i = 0; i < n; i++) mu += ds.Rows[i][j]; mu /= n;
                double s = 0; for (int i = 0; i < n; i++) { double d = ds.Rows[i][j] - mu; s += d * d; }
                s = Math.Sqrt(s / n); if (s == 0) s = 1e-8;
                mean[j] = mu; std[j] = s;
            }
            var Z = new double[n][];
            for (int i = 0; i < n; i++) { Z[i] = new double[m]; for (int j = 0; j < m; j++) Z[i][j] = (ds.Rows[i][j] - mean[j]) / std[j]; }
            return Z;
        }

        public ClusterResult Run(MLDataset ds)
        {
            if (Type == ClustererType.KModes) return RunKModes(ds);
            int n = ds.RowCount;
            if (n == 0 || ds.ColCount == 0) throw new InvalidOperationException("Clustering needs at least one numeric column and one row.");
            var Z = Standardize(ds, out var mean, out var std, StandardizeFeatures);

            int[] labels; double[][] centroids = null; double cost = double.NaN; int[] medoids = null;
            var metric = Type == ClustererType.KMedoids ? Metric : ClusterMetric.Euclidean;
            switch (Type)
            {
                case ClustererType.KMeans: labels = KMeansBest(Z, K, new Random(Seed), NInit, out centroids, out cost); break;
                case ClustererType.KMedoids:
                    labels = KMedoidsBest(Z, K, new Random(Seed), out medoids, out cost);
                    centroids = medoids.Select(i => (double[])Z[i].Clone()).ToArray();
                    break;
                case ClustererType.Fuzzy: labels = FuzzyRun(Z, out centroids); break;
                case ClustererType.DBSCAN: labels = DbscanRun(Z); break;
                default: labels = HierarchicalRun(Z); break;
            }

            var clusters = labels.Where(l => l >= 0).Distinct().OrderBy(v => v).ToArray();
            int nc = clusters.Length;
            var sizes = new int[nc];
            for (int i = 0; i < n; i++) if (labels[i] >= 0) sizes[Array.IndexOf(clusters, labels[i])]++;

            double sil = (nc >= 2) ? Silhouette(n, labels, (a, b) => Distance(Z[a], Z[b], metric)) : 0.0;
            var proj = Pca2D(Z);

            string info = Type switch
            {
                ClustererType.KMeans => $"K-Means ({(Init == KMeansInit.KMeansPlusPlus ? "k-means++" : "random")} init): {nc} clusters",
                ClustererType.KMedoids => $"K-Medoids ({(MedoidMethod == KMedoidsMethod.Pam ? "PAM" : "alternate")}, {metric.ToString().ToLowerInvariant()}): {nc} clusters",
                _ => $"{Type}: {nc} clusters"
            };
            return new ClusterResult
            {
                Type = Type, Labels = labels, NumClusters = nc, Silhouette = sil,
                ClusterSizes = sizes, Proj2D = proj, FeatureNames = ds.Headers.ToArray(),
                Means = mean, Stds = std, Centroids = centroids, StdX = Z,
                Cost = cost, Metric = metric, MedoidRows = medoids,
                Info = info + (labels.Any(l => l < 0) ? $", {labels.Count(l => l < 0)} noise pts" : "")
            };
        }

        private static double Dist2(double[] a, double[] b) { double s = 0; for (int j = 0; j < a.Length; j++) { double d = a[j] - b[j]; s += d * d; } return s; }

        public static double Distance(double[] a, double[] b, ClusterMetric metric)
        {
            if (metric == ClusterMetric.Euclidean) return Math.Sqrt(Dist2(a, b));
            double s = 0; for (int j = 0; j < a.Length; j++) s += Math.Abs(a[j] - b[j]);
            return s;
        }

        // ---- K-Means (Lloyd) ----
        // Best of `starts` runs (lowest WCSS); every start draws from the same random stream, like scikit-learn.
        private int[] KMeansBest(double[][] Z, int kWanted, Random rng, int starts, out double[][] centroids, out double wcss)
        {
            int[] best = null; centroids = null; wcss = double.MaxValue;
            for (int s = 0; s < Math.Max(1, starts); s++)
            {
                var labels = KMeansRun(Z, kWanted, rng, out var c, out double w);
                if (best == null || w < wcss) { best = labels; centroids = c; wcss = w; }
            }
            return best;
        }

        private int[] KMeansRun(double[][] Z, int kWanted, Random rng, out double[][] centroids, out double wcss)
        {
            int n = Z.Length, m = Z[0].Length, k = Math.Max(1, Math.Min(kWanted, n));
            centroids = Init == KMeansInit.KMeansPlusPlus
                ? KMeansPlusPlus(Z, k, rng)
                : Enumerable.Range(0, n).OrderBy(_ => rng.Next()).Take(k).Select(i => (double[])Z[i].Clone()).ToArray();
            var labels = new int[n];
            for (int i = 0; i < n; i++) labels[i] = -1;
            for (int it = 0; it < Math.Max(1, Iterations); it++)
            {
                bool changed = false;
                for (int i = 0; i < n; i++)
                {
                    int best = 0; double bd = double.MaxValue;
                    for (int c = 0; c < k; c++) { double d = Dist2(Z[i], centroids[c]); if (d < bd) { bd = d; best = c; } }
                    if (labels[i] != best) { labels[i] = best; changed = true; }
                }
                if (!changed) break;
                var sum = new double[k][]; var cnt = new int[k];
                for (int c = 0; c < k; c++) sum[c] = new double[m];
                for (int i = 0; i < n; i++) { cnt[labels[i]]++; for (int j = 0; j < m; j++) sum[labels[i]][j] += Z[i][j]; }
                for (int c = 0; c < k; c++) if (cnt[c] > 0) for (int j = 0; j < m; j++) centroids[c][j] = sum[c][j] / cnt[c];
            }
            wcss = 0; for (int i = 0; i < n; i++) wcss += Dist2(Z[i], centroids[labels[i]]);
            return labels;
        }

        // Greedy k-means++ (Arthur & Vassilvitskii 2007, scikit-learn variant): each new center is the best of
        // 2 + ln(k) candidates drawn with probability proportional to the squared distance to the nearest center.
        private static double[][] KMeansPlusPlus(double[][] Z, int k, Random rng)
            => SeedPlusPlus(Z.Length, k, rng, (a, b) => Dist2(Z[a], Z[b])).Select(i => (double[])Z[i].Clone()).ToArray();

        // Shared ++ seeding over row indices; `weight(a, b)` is the sampling weight (squared distance for K-Means).
        private static int[] SeedPlusPlus(int n, int k, Random rng, Func<int, int, double> weight)
        {
            var chosen = new List<int> { rng.Next(n) };
            var closest = new double[n];
            for (int i = 0; i < n; i++) closest[i] = weight(chosen[0], i);
            int trials = 2 + (int)Math.Log(k);
            while (chosen.Count < k)
            {
                double total = closest.Sum();
                int bestCand = -1; double bestPot = double.MaxValue; double[] bestClosest = null;
                for (int t = 0; t < trials; t++)
                {
                    int cand;
                    if (total <= 0)
                    {
                        // Every row coincides with a chosen center: take any row not chosen yet.
                        var free = Enumerable.Range(0, n).Where(i => !chosen.Contains(i)).ToArray();
                        cand = free.Length > 0 ? free[rng.Next(free.Length)] : chosen[0];
                    }
                    else
                    {
                        double r = rng.NextDouble() * total, acc = 0; cand = n - 1;
                        for (int i = 0; i < n; i++) { acc += closest[i]; if (acc >= r) { cand = i; break; } }
                    }
                    var next = new double[n]; double pot = 0;
                    for (int i = 0; i < n; i++) { next[i] = Math.Min(closest[i], weight(cand, i)); pot += next[i]; }
                    if (pot < bestPot) { bestPot = pot; bestCand = cand; bestClosest = next; }
                }
                chosen.Add(bestCand); closest = bestClosest;
            }
            return chosen.ToArray();
        }

        // ---- K-Medoids ----
        private int[] KMedoidsBest(double[][] Z, int kWanted, Random rng, out int[] medoids, out double cost)
        {
            int k = Math.Max(1, Math.Min(kWanted, Z.Length));
            if (MedoidMethod == KMedoidsMethod.Pam) return PamRun(Z, k, out medoids, out cost);
            int[] best = null; medoids = null; cost = double.MaxValue;
            for (int s = 0; s < Math.Max(1, NInit); s++)
            {
                var labels = AlternateRun(Z, k, rng, out var med, out double c);
                if (best == null || c < cost) { best = labels; medoids = med; cost = c; }
            }
            return best;
        }

        // PAM: BUILD picks k medoids greedily, SWAP then applies the best medoid/non-medoid exchange
        // until no exchange lowers the total distance (FastPAM1 evaluation: same result as classic PAM, O(n^2) per pass).
        private int[] PamRun(double[][] Z, int k, out int[] medoids, out double cost)
        {
            int n = Z.Length;
            if (n > MaxPamRows)
                throw new InvalidOperationException($"K-Medoids PAM supports up to {MaxPamRows} rows; this dataset has {n}. Choose the Alternate method instead.");
            var D = new float[n][];
            for (int i = 0; i < n; i++) D[i] = new float[n];
            for (int i = 0; i < n; i++) for (int j = 0; j < i; j++) D[i][j] = D[j][i] = (float)Distance(Z[i], Z[j], Metric);

            // BUILD
            var med = new List<int>();
            var isMed = new bool[n];
            var dn = new double[n];
            { int best = 0; double bs = double.MaxValue; for (int i = 0; i < n; i++) { double s = 0; for (int j = 0; j < n; j++) s += D[i][j]; if (s < bs) { bs = s; best = i; } } med.Add(best); isMed[best] = true; for (int j = 0; j < n; j++) dn[j] = D[best][j]; }
            while (med.Count < k)
            {
                int best = -1; double bg = -1;
                for (int i = 0; i < n; i++)
                {
                    if (isMed[i]) continue;
                    double g = 0; for (int j = 0; j < n; j++) { double d = D[i][j]; if (d < dn[j]) g += dn[j] - d; }
                    if (g > bg) { bg = g; best = i; }
                }
                med.Add(best); isMed[best] = true;
                for (int j = 0; j < n; j++) dn[j] = Math.Min(dn[j], D[best][j]);
            }

            // SWAP
            var near = new int[n]; var ds = new double[n];
            void Refresh()
            {
                for (int j = 0; j < n; j++)
                {
                    double a = double.MaxValue, b = double.MaxValue; int ia = 0;
                    for (int c = 0; c < med.Count; c++)
                    {
                        double d = D[med[c]][j];
                        if (d < a) { b = a; a = d; ia = c; } else if (d < b) b = d;
                    }
                    dn[j] = a; ds[j] = b; near[j] = ia;
                }
            }
            Refresh();
            var removal = new double[k]; var delta = new double[k];
            for (int it = 0; it < Math.Max(1, Iterations) && k < n; it++)
            {
                Array.Clear(removal, 0, k);
                for (int j = 0; j < n; j++) removal[near[j]] += (k > 1 ? ds[j] : 0) - dn[j];
                double bestDelta = -1e-9; int bestM = -1, bestH = -1;
                for (int h = 0; h < n; h++)
                {
                    if (isMed[h]) continue;
                    Array.Copy(removal, delta, k);
                    double shared = 0;
                    for (int j = 0; j < n; j++)
                    {
                        double dhj = D[h][j];
                        if (dhj < dn[j]) { shared += dhj - dn[j]; delta[near[j]] += dn[j] - (k > 1 ? ds[j] : 0); }
                        else if (k > 1 && dhj < ds[j]) delta[near[j]] += dhj - ds[j];
                    }
                    if (k == 1) { delta[0] = 0; for (int j = 0; j < n; j++) delta[0] += D[h][j] - dn[j]; shared = 0; }
                    for (int c = 0; c < k; c++)
                    {
                        double total = delta[c] + shared;
                        if (total < bestDelta) { bestDelta = total; bestM = c; bestH = h; }
                    }
                }
                if (bestM < 0) break;
                isMed[med[bestM]] = false; med[bestM] = bestH; isMed[bestH] = true;
                Refresh();
            }
            medoids = med.ToArray();
            cost = dn.Sum();
            return near.ToArray();
        }

        // Alternate (Voronoi iteration, scikit-learn-extra's default): assign rows to the nearest medoid, then move
        // each medoid to the row of its cluster with the smallest total distance; k-medoids++ start (squared distances).
        private int[] AlternateRun(double[][] Z, int k, Random rng, out int[] medoids, out double cost)
        {
            int n = Z.Length;
            var med = SeedPlusPlus(n, k, rng, (a, b) => { double d = Distance(Z[a], Z[b], Metric); return d * d; });
            var labels = new int[n];
            for (int it = 0; it < Math.Max(1, Iterations); it++)
            {
                for (int i = 0; i < n; i++)
                {
                    int best = 0; double bd = double.MaxValue;
                    for (int c = 0; c < k; c++) { double d = Distance(Z[i], Z[med[c]], Metric); if (d < bd) { bd = d; best = c; } }
                    labels[i] = best;
                }
                bool changed = false;
                for (int c = 0; c < k; c++)
                {
                    var members = Enumerable.Range(0, n).Where(i => labels[i] == c).ToArray();
                    if (members.Length == 0) continue;
                    int bestRow = med[c]; double bestSum = double.MaxValue;
                    foreach (int cand in members)
                    {
                        double s = 0; foreach (int i in members) { s += Distance(Z[cand], Z[i], Metric); if (s >= bestSum) break; }
                        if (s < bestSum || (s == bestSum && cand == med[c])) { bestSum = s; bestRow = cand; }
                    }
                    if (bestRow != med[c]) { med[c] = bestRow; changed = true; }
                }
                if (!changed) break;
            }
            cost = 0;
            for (int i = 0; i < n; i++)
            {
                int best = 0; double bd = double.MaxValue;
                for (int c = 0; c < k; c++) { double d = Distance(Z[i], Z[med[c]], Metric); if (d < bd) { bd = d; best = c; } }
                labels[i] = best; cost += bd;
            }
            medoids = med;
            return labels;
        }

        // ---- K-Modes (Huang 1998) on categorical columns ----
        public static string CategoryKey(string v) => CsvText.IsMissingToken(v) ? "(missing)" : v.Trim();

        // Text columns plus numeric columns with at most 20 distinct values; all columns if none qualify.
        public static string[] DefaultCategoricalColumns(MLDataset ds)
        {
            var (names, rows) = CategoricalSource(ds);
            var picked = new List<string>();
            for (int j = 0; j < names.Length; j++)
            {
                bool isText = ds.AllHeaders != null && ds.Quality?.TextColumns != null && ds.Quality.TextColumns.Contains(j) && ReferenceEquals(names, ds.AllHeaders);
                int distinct = rows.Select(r => CategoryKey(r[j])).Distinct().Take(21).Count();
                if (isText || distinct <= 20) picked.Add(names[j]);
            }
            return picked.Count > 0 ? picked.ToArray() : names.ToArray();
        }

        // Every column of the imported file (text included) when available, otherwise the numeric rows as text.
        public static (string[] names, string[][] rows) CategoricalSource(MLDataset ds)
        {
            if (ds.AllHeaders != null && ds.RawRows != null && ds.RawRows.Length > 0) return (ds.AllHeaders, ds.RawRows);
            var rows = ds.Rows.Select(r => r.Select(v => v.ToString("R", System.Globalization.CultureInfo.InvariantCulture)).ToArray()).ToArray();
            return (ds.Headers, rows);
        }

        private ClusterResult RunKModes(MLDataset ds)
        {
            var (names, rows, codes, cats) = EncodeCategorical(ds);
            int n = codes.Length;
            var labels = KModesBest(codes, cats, K, new Random(Seed), out var modes, out double cost);
            var clusters = labels.Distinct().OrderBy(v => v).ToArray();
            var sizes = clusters.Select(c => labels.Count(l => l == c)).ToArray();
            int m = names.Length;
            double sil = clusters.Length >= 2 ? Silhouette(n, labels, (a, b) => { int d = 0; for (int j = 0; j < m; j++) if (codes[a][j] != codes[b][j]) d++; return d; }) : 0.0;
            return new ClusterResult
            {
                Type = ClustererType.KModes, Labels = labels, NumClusters = clusters.Length, Silhouette = sil,
                ClusterSizes = sizes, Proj2D = Pca2DOneHot(codes, cats.Select(c => c.Count).ToArray()), FeatureNames = names,
                CategoryColumns = names, Cost = cost,
                Modes = modes.Select(md => md.Select((code, j) => cats[j][code]).ToArray()).ToArray(),
                Info = $"K-Modes ({ModesInit.ToString()} init, {m} categorical columns): {clusters.Length} clusters"
            };
        }

        // Integer codes per column (category list in first-seen order).
        private (string[] names, string[][] rows, int[][] codes, List<string>[] cats) EncodeCategorical(MLDataset ds)
        {
            var (allNames, allRows) = CategoricalSource(ds);
            var want = CategoricalColumns ?? DefaultCategoricalColumns(ds);
            var idx = want.Select(w => Array.IndexOf(allNames, w)).Where(i => i >= 0).Distinct().ToArray();
            if (idx.Length == 0) throw new InvalidOperationException("K-Modes needs at least one categorical column. Tick the columns to use.");
            if (allRows.Length == 0) throw new InvalidOperationException("K-Modes needs at least one row.");
            var names = idx.Select(i => allNames[i]).ToArray();
            int n = allRows.Length, m = idx.Length;
            var cats = new List<string>[m]; var maps = new Dictionary<string, int>[m];
            for (int j = 0; j < m; j++) { cats[j] = new List<string>(); maps[j] = new Dictionary<string, int>(StringComparer.Ordinal); }
            var codes = new int[n][];
            for (int i = 0; i < n; i++)
            {
                codes[i] = new int[m];
                for (int j = 0; j < m; j++)
                {
                    string key = CategoryKey(allRows[i][idx[j]]);
                    if (!maps[j].TryGetValue(key, out int code)) { code = cats[j].Count; maps[j][key] = code; cats[j].Add(key); }
                    codes[i][j] = code;
                }
            }
            return (names, allRows, codes, cats);
        }

        private int[] KModesBest(int[][] X, List<string>[] cats, int kWanted, Random rng, out int[][] modes, out double cost)
        {
            int starts = ModesInit == KModesInit.Cao ? 1 : Math.Max(1, NInit);
            int[] best = null; modes = null; cost = double.MaxValue;
            for (int s = 0; s < starts; s++)
            {
                var labels = KModesRun(X, cats, kWanted, rng, out var md, out double c);
                if (best == null || c < cost) { best = labels; modes = md; cost = c; }
            }
            return best;
        }

        private static int Mismatch(int[] a, int[] b) { int d = 0; for (int j = 0; j < a.Length; j++) if (a[j] != b[j]) d++; return d; }

        private int[] KModesRun(int[][] X, List<string>[] cats, int kWanted, Random rng, out int[][] modes, out double cost)
        {
            int n = X.Length, m = X[0].Length;
            int distinctRows = X.Select(r => string.Join(",", r)).Distinct().Count();
            int k = Math.Max(1, Math.Min(kWanted, distinctRows));
            var freq = new Dictionary<int, int>[m];
            for (int j = 0; j < m; j++) { freq[j] = new Dictionary<int, int>(); foreach (var r in X) freq[j][r[j]] = freq[j].GetValueOrDefault(r[j]) + 1; }

            modes = ModesInit switch
            {
                KModesInit.Cao => CaoInit(X, freq, k),
                KModesInit.Huang => HuangInit(X, freq, k, rng),
                _ => Enumerable.Range(0, n).OrderBy(_ => rng.Next()).GroupBy(i => string.Join(",", X[i])).Select(g => g.First()).Take(k).Select(i => (int[])X[i].Clone()).ToArray()
            };
            var labels = new int[n];
            for (int i = 0; i < n; i++) labels[i] = -1;
            for (int it = 0; it < Math.Max(1, Iterations); it++)
            {
                bool changed = false;
                for (int i = 0; i < n; i++)
                {
                    int best = 0, bd = int.MaxValue;
                    for (int c = 0; c < k; c++) { int d = Mismatch(X[i], modes[c]); if (d < bd) { bd = d; best = c; } }
                    if (labels[i] != best) { labels[i] = best; changed = true; }
                }
                if (!changed) break;
                // New mode = most frequent category of each column inside the cluster (ties: first category seen).
                for (int c = 0; c < k; c++)
                {
                    var members = Enumerable.Range(0, n).Where(i => labels[i] == c).ToArray();
                    if (members.Length == 0) continue;
                    for (int j = 0; j < m; j++)
                    {
                        var counts = new int[cats[j].Count];
                        foreach (int i in members) counts[X[i][j]]++;
                        int bestCode = 0; for (int v = 1; v < counts.Length; v++) if (counts[v] > counts[bestCode]) bestCode = v;
                        modes[c][j] = bestCode;
                    }
                }
            }
            cost = 0; for (int i = 0; i < n; i++) cost += Mismatch(X[i], modes[labels[i]]);
            return labels;
        }

        // Cao, Liang & Bai (2009): start from the densest row, then pick rows that are both dense and far from the chosen ones.
        private static int[][] CaoInit(int[][] X, Dictionary<int, int>[] freq, int k)
        {
            int n = X.Length, m = X[0].Length;
            var dens = new double[n];
            for (int i = 0; i < n; i++) { double s = 0; for (int j = 0; j < m; j++) s += freq[j][X[i][j]]; dens[i] = s / ((double)n * m); }
            var chosen = new List<int> { Array.IndexOf(dens, dens.Max()) };
            while (chosen.Count < k)
            {
                int best = -1; double bv = -1;
                for (int i = 0; i < n; i++)
                {
                    double v = double.MaxValue;
                    foreach (int c in chosen) v = Math.Min(v, dens[i] * Mismatch(X[i], X[c]));
                    if (v > bv) { bv = v; best = i; }
                }
                chosen.Add(best);
            }
            return chosen.Select(i => (int[])X[i].Clone()).ToArray();
        }

        // Huang (1998): draw each column's value by frequency, then replace each draft mode with the nearest unused row.
        private static int[][] HuangInit(int[][] X, Dictionary<int, int>[] freq, int k, Random rng)
        {
            int n = X.Length, m = X[0].Length;
            var used = new HashSet<string>(); var modes = new int[k][];
            for (int c = 0; c < k; c++)
            {
                var draft = new int[m];
                for (int j = 0; j < m; j++)
                {
                    double r = rng.NextDouble() * n, acc = 0;
                    foreach (var kv in freq[j].OrderBy(kv => kv.Key)) { acc += kv.Value; draft[j] = kv.Key; if (acc >= r) break; }
                }
                int best = -1, bd = int.MaxValue;
                for (int i = 0; i < n; i++)
                {
                    if (used.Contains(string.Join(",", X[i]))) continue;
                    int d = Mismatch(X[i], draft); if (d < bd) { bd = d; best = i; }
                }
                if (best < 0) best = rng.Next(n);
                used.Add(string.Join(",", X[best]));
                modes[c] = (int[])X[best].Clone();
            }
            return modes;
        }

        // ---- Fuzzy C-Means (hard labels = argmax membership) ----
        private int[] FuzzyRun(double[][] Z, out double[][] centroids)
        {
            int n = Z.Length, m = Z[0].Length, k = Math.Max(1, Math.Min(K, n));
            double mm = Math.Max(1.01, Fuzziness);
            var rng = new Random(Seed);
            var U = new double[n][];
            for (int i = 0; i < n; i++) { U[i] = new double[k]; double s = 0; for (int c = 0; c < k; c++) { U[i][c] = rng.NextDouble(); s += U[i][c]; } for (int c = 0; c < k; c++) U[i][c] /= s; }
            centroids = new double[k][]; for (int c = 0; c < k; c++) centroids[c] = new double[m];
            for (int it = 0; it < Iterations; it++)
            {
                for (int c = 0; c < k; c++)
                {
                    var num = new double[m]; double den = 0;
                    for (int i = 0; i < n; i++) { double w = Math.Pow(U[i][c], mm); den += w; for (int j = 0; j < m; j++) num[j] += w * Z[i][j]; }
                    if (den < 1e-12) den = 1e-12;
                    for (int j = 0; j < m; j++) centroids[c][j] = num[j] / den;
                }
                for (int i = 0; i < n; i++)
                {
                    for (int c = 0; c < k; c++)
                    {
                        double dic = Math.Sqrt(Dist2(Z[i], centroids[c])) + 1e-12, s = 0;
                        for (int c2 = 0; c2 < k; c2++) { double d2 = Math.Sqrt(Dist2(Z[i], centroids[c2])) + 1e-12; s += Math.Pow(dic / d2, 2.0 / (mm - 1)); }
                        U[i][c] = 1.0 / s;
                    }
                }
            }
            var labels = new int[n];
            for (int i = 0; i < n; i++) { int bi = 0; for (int c = 1; c < k; c++) if (U[i][c] > U[i][bi]) bi = c; labels[i] = bi; }
            return labels;
        }

        // ---- DBSCAN ----
        private int[] DbscanRun(double[][] Z)
        {
            int n = Z.Length; var labels = new int[n]; for (int i = 0; i < n; i++) labels[i] = -2; // unvisited
            double eps2 = Eps * Eps; int cid = -1;
            List<int> Region(int p) { var r = new List<int>(); for (int q = 0; q < n; q++) if (Dist2(Z[p], Z[q]) <= eps2) r.Add(q); return r; }
            for (int p = 0; p < n; p++)
            {
                if (labels[p] != -2) continue;
                var neigh = Region(p);
                if (neigh.Count < MinPts) { labels[p] = -1; continue; }
                cid++; labels[p] = cid;
                var seeds = new Queue<int>(neigh.Where(q => q != p));
                while (seeds.Count > 0)
                {
                    int q = seeds.Dequeue();
                    if (labels[q] == -1) labels[q] = cid;
                    if (labels[q] != -2) continue;
                    labels[q] = cid;
                    var qn = Region(q);
                    if (qn.Count >= MinPts) foreach (var x in qn) if (labels[x] == -2 || labels[x] == -1) seeds.Enqueue(x);
                }
            }
            for (int i = 0; i < n; i++) if (labels[i] == -2) labels[i] = -1;
            return labels;
        }

        // ---- Elbow method: cost for k = 1..kMax ----
        // K-Means: within-cluster sum of squares (WCSS); K-Medoids: total distance to the medoids;
        // K-Modes: total mismatches. Randomly started methods keep the best of several starts per k
        // so the curve is smooth and repeatable; PAM and Cao are deterministic and run once.
        public (int k, double wcss)[] ElbowCurve(MLDataset ds, int kMax, int restarts = 5) =>
            ElbowDiagnostics(ds, kMax, restarts).Select(p => (p.K, p.Cost)).ToArray();

        // Rows used for silhouette-by-k charts: all rows up to this many, otherwise a fixed random sample
        // (like scikit-learn's silhouette_score sample_size), so the chart stays fast on large data.
        public const int SilhouetteSampleRows = 2000;

        // Elbow curve plus, for every k, the labels of the kept run and their silhouette (NaN for k = 1).
        public KScore[] ElbowDiagnostics(MLDataset ds, int kMax, int restarts = 5)
        {
            if (Type == ClustererType.KModes)
            {
                var (_, _, codes, cats) = EncodeCategorical(ds);
                int topM = Math.Max(1, Math.Min(kMax, codes.Length));
                var curveM = new KScore[topM];
                int m = codes.Length == 0 ? 0 : codes[0].Length;
                double Mismatch(int a, int b) { int d = 0; for (int j = 0; j < m; j++) if (codes[a][j] != codes[b][j]) d++; return d; }
                for (int k = 1; k <= topM; k++)
                {
                    var rng = new Random(Seed + k);
                    int starts = ModesInit == KModesInit.Cao ? 1 : Math.Max(restarts, NInit);
                    double best = double.MaxValue; int[] bestLabels = null;
                    for (int r = 0; r < starts; r++)
                    {
                        var labels = KModesRun(codes, cats, k, rng, out _, out double c);
                        if (c < best) { best = c; bestLabels = labels; }
                    }
                    curveM[k - 1] = new KScore(k, best, SampledSilhouette(bestLabels, Mismatch), bestLabels);
                }
                return curveM;
            }
            var Z = Standardize(ds, out _, out _, StandardizeFeatures);
            int top = Math.Max(1, Math.Min(kMax, Z.Length));
            var metric = Type == ClustererType.KMedoids ? Metric : ClusterMetric.Euclidean;
            var curve = new KScore[top];
            for (int k = 1; k <= top; k++)
            {
                var rng = new Random(Seed + k);
                double best; int[] labels;
                if (Type == ClustererType.KMedoids)
                {
                    int saved = NInit;
                    NInit = MedoidMethod == KMedoidsMethod.Pam ? 1 : Math.Max(restarts, NInit);
                    try { labels = KMedoidsBest(Z, k, rng, out _, out best); } finally { NInit = saved; }
                }
                else labels = KMeansBest(Z, k, rng, Math.Max(restarts, NInit), out _, out best);
                curve[k - 1] = new KScore(k, best, SampledSilhouette(labels, (a, b) => Distance(Z[a], Z[b], metric)), labels);
            }
            return curve;
        }

        // Silhouette and labels for every cut k = 1..kMax of a dendrogram built on `ds` with these settings.
        public KScore[] DendrogramDiagnostics(MLDataset ds, Dendrogram tree, int kMax)
        {
            var Z = Standardize(ds, out _, out _, StandardizeFeatures);
            int top = Math.Max(1, Math.Min(kMax, Math.Min(tree.N, Z.Length)));
            var scores = new KScore[top];
            for (int k = 1; k <= top; k++)
            {
                var labels = tree.Cut(k);
                scores[k - 1] = new KScore(k, double.NaN, SampledSilhouette(labels, (a, b) => Distance(Z[a], Z[b], ClusterMetric.Euclidean)), labels);
            }
            return scores;
        }

        // Mean silhouette over all rows, or over a fixed random sample of SilhouetteSampleRows rows.
        private double SampledSilhouette(int[] labels, Func<int, int, double> dist)
        {
            if (labels == null || labels.Where(l => l >= 0).Distinct().Count() < 2) return double.NaN;
            int n = labels.Length;
            if (n <= SilhouetteSampleRows) return Silhouette(n, labels, dist);
            var rng = new Random(Seed);
            var idx = Enumerable.Range(0, n).OrderBy(_ => rng.Next()).Take(SilhouetteSampleRows).ToArray();
            var sub = idx.Select(i => labels[i]).ToArray();
            if (sub.Where(l => l >= 0).Distinct().Count() < 2) return double.NaN;
            return Silhouette(sub.Length, sub, (a, b) => dist(idx[a], idx[b]));
        }

        // Suggested elbow: the point farthest from the straight line joining the curve's ends.
        public static int SuggestElbow((int k, double wcss)[] curve)
        {
            if (curve.Length < 3) return curve.Length > 0 ? curve[^1].k : 1;
            double x1 = curve[0].k, y1 = curve[0].wcss, x2 = curve[^1].k, y2 = curve[^1].wcss;
            double xr = x2 - x1, yr = Math.Abs(y1 - y2) < 1e-12 ? 1 : y1 - y2;
            int best = curve[0].k; double bd = -1;
            foreach (var (k, w) in curve)
            {
                double x = (k - x1) / xr, y = (y1 - w) / yr;     // normalized to the unit square
                double d = Math.Abs(y - x) / Math.Sqrt(2);
                if (d > bd) { bd = d; best = k; }
            }
            return best;
        }

        // ---- Agglomerative hierarchical: full tree via Lance-Williams updates ----
        public Dendrogram BuildDendrogram(MLDataset ds) => BuildDendrogram(Standardize(ds, out _, out _, StandardizeFeatures));

        private Dendrogram BuildDendrogram(double[][] Z)
        {
            int n = Z.Length;
            if (n > MaxHierarchicalRows)
                throw new InvalidOperationException($"Hierarchical clustering supports up to {MaxHierarchicalRows} rows; this dataset has {n}.");
            string link = Linkage == "single" || Linkage == "complete" ? Linkage : "average";
            var D = new double[n][];
            for (int i = 0; i < n; i++) { D[i] = new double[n]; for (int j = 0; j < i; j++) D[i][j] = D[j][i] = Math.Sqrt(Dist2(Z[i], Z[j])); }
            var active = new List<int>(Enumerable.Range(0, n));
            var nodeOf = Enumerable.Range(0, n).ToArray();   // row/col slot -> tree node id
            var size = Enumerable.Repeat(1, n).ToArray();
            int merges = Math.Max(0, n - 1);
            var tree = new Dendrogram { N = n, Linkage = link, Left = new int[merges], Right = new int[merges], Height = new double[merges], Size = new int[merges] };
            for (int step = 0; step < merges; step++)
            {
                int a = -1, b = -1; double bd = double.MaxValue;
                for (int x = 0; x < active.Count; x++)
                    for (int y = x + 1; y < active.Count; y++)
                    { double d = D[active[x]][active[y]]; if (d < bd) { bd = d; a = active[x]; b = active[y]; } }
                foreach (int k in active)
                {
                    if (k == a || k == b) continue;
                    double da = D[k][a], db = D[k][b];
                    double nd = link == "single" ? Math.Min(da, db) : link == "complete" ? Math.Max(da, db)
                        : (size[a] * da + size[b] * db) / (size[a] + size[b]);
                    D[k][a] = D[a][k] = nd;
                }
                tree.Left[step] = nodeOf[a]; tree.Right[step] = nodeOf[b];
                tree.Height[step] = bd; size[a] += size[b]; tree.Size[step] = size[a];
                nodeOf[a] = n + step; active.Remove(b);
            }
            // Leaf order: iterative depth-first walk from the root.
            var order = new List<int>(n);
            var stack = new Stack<int>(); if (n > 0) stack.Push(n > 1 ? 2 * n - 2 : 0);
            while (stack.Count > 0)
            {
                int node = stack.Pop();
                if (node < n) { order.Add(node); continue; }
                stack.Push(tree.Right[node - n]); stack.Push(tree.Left[node - n]);
            }
            tree.LeafOrder = order.ToArray();
            return tree;
        }

        private int[] HierarchicalRun(double[][] Z)
        {
            var tree = Precomputed != null && Precomputed.N == Z.Length ? Precomputed : BuildDendrogram(Z);
            return tree.Cut(K);
        }

        // ---- silhouette with the method's own distance (euclidean, manhattan or mismatches) ----
        private static double Silhouette(int n, int[] labels, Func<int, int, double> dist)
        {
            var clusters = labels.Where(l => l >= 0).Distinct().ToArray();
            var byCluster = clusters.ToDictionary(c => c, c => Enumerable.Range(0, n).Where(i => labels[i] == c).ToArray());
            double total = 0; int cnt = 0;
            for (int i = 0; i < n; i++)
            {
                if (labels[i] < 0) continue;
                var own = byCluster[labels[i]];
                if (own.Length <= 1) { continue; }
                double a = 0; foreach (int j in own) if (j != i) a += dist(i, j); a /= own.Length - 1;
                double b = double.MaxValue;
                foreach (var c in clusters)
                {
                    if (c == labels[i]) continue;
                    double mean = 0; foreach (int j in byCluster[c]) mean += dist(i, j); mean /= byCluster[c].Length;
                    if (mean < b) b = mean;
                }
                double den = Math.Max(a, b);
                total += den > 0 ? (b - a) / den : 0; cnt++;
            }
            return cnt > 0 ? total / cnt : 0;
        }

        // ---- 2D view for K-Modes: PCA of the one-hot (indicator) matrix, by power iteration on sparse rows ----
        private static double[][] Pca2DOneHot(int[][] codes, int[] catCounts)
        {
            int n = codes.Length, m = catCounts.Length;
            var offset = new int[m]; int p = 0;
            for (int j = 0; j < m; j++) { offset[j] = p; p += catCounts[j]; }
            var mean = new double[p];
            foreach (var r in codes) for (int j = 0; j < m; j++) mean[offset[j] + r[j]] += 1.0 / n;
            // y = Xc v  (n),  w = Xc^T y (p)
            double[] Mul(double[] v)
            {
                double mv = 0; for (int q = 0; q < p; q++) mv += mean[q] * v[q];
                var y = new double[n];
                for (int i = 0; i < n; i++) { double s = -mv; for (int j = 0; j < m; j++) s += v[offset[j] + codes[i][j]]; y[i] = s; }
                var w = new double[p]; double sy = y.Sum();
                for (int i = 0; i < n; i++) for (int j = 0; j < m; j++) w[offset[j] + codes[i][j]] += y[i];
                for (int q = 0; q < p; q++) w[q] -= mean[q] * sy;
                return w;
            }
            var rng = new Random(0);
            var comps = new List<double[]>();
            for (int c = 0; c < 2; c++)
            {
                var v = Enumerable.Range(0, p).Select(_ => rng.NextDouble() - 0.5).ToArray();
                for (int it = 0; it < 200; it++)
                {
                    var w = Mul(v);
                    foreach (var u in comps) { double d = 0; for (int q = 0; q < p; q++) d += w[q] * u[q]; for (int q = 0; q < p; q++) w[q] -= d * u[q]; }
                    double norm = Math.Sqrt(w.Sum(x => x * x));
                    if (norm < 1e-12) break;
                    double diff = 0; for (int q = 0; q < p; q++) { double nv = w[q] / norm; diff += Math.Abs(nv - v[q]); v[q] = nv; }
                    if (diff < 1e-9) break;
                }
                comps.Add(v);
            }
            var shift = comps.Select(u => { double s = 0; for (int q = 0; q < p; q++) s += mean[q] * u[q]; return s; }).ToArray();
            var proj = new double[n][];
            for (int i = 0; i < n; i++)
            {
                proj[i] = new double[2];
                for (int c = 0; c < 2; c++)
                {
                    double s = -shift[c]; for (int j = 0; j < m; j++) s += comps[c][offset[j] + codes[i][j]];
                    proj[i][c] = s;
                }
            }
            return proj;
        }

        // ---- PCA to 2D for the scatter ----
        private static double[][] Pca2D(double[][] Z)
        {
            int n = Z.Length, m = Z[0].Length;
            var cov = Matrix<double>.Build.Dense(m, m);
            for (int a = 0; a < m; a++)
                for (int b = 0; b < m; b++)
                {
                    double s = 0; for (int i = 0; i < n; i++) s += Z[i][a] * Z[i][b];
                    cov[a, b] = s / n;
                }
            var evd = cov.Evd(MathNet.Numerics.LinearAlgebra.Symmetricity.Symmetric);
            var vals = evd.EigenValues.Real().ToArray();
            var vecs = evd.EigenVectors;
            var order = Enumerable.Range(0, m).OrderByDescending(i => vals[i]).ToArray();
            int p1 = order[0], p2 = m > 1 ? order[1] : order[0];
            var proj = new double[n][];
            for (int i = 0; i < n; i++)
            {
                double a = 0, b = 0;
                for (int j = 0; j < m; j++) { a += Z[i][j] * vecs[j, p1]; b += Z[i][j] * vecs[j, p2]; }
                proj[i] = new[] { a, b };
            }
            return proj;
        }
    }
}
