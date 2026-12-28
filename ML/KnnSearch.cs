using System;
using System.Collections.Generic;
using System.Linq;

namespace ArchiAI.ML
{
    // Neighbor search for KNN, like scikit-learn's algorithm= option: "brute" (compare with every
    // training row), "kd_tree" or "ball_tree". The trees only skip parts of the training data that
    // cannot hold one of the k nearest rows, so every method returns exactly the same neighbors in
    // the same order (by distance, ties by training order) and the same predictions. Only speed differs.
    public sealed class KnnSearch
    {
        public const int DefaultLeafSize = 30;   // scikit-learn's default leaf_size

        // Most training rows a tree leaf may hold before it is split (scikit-learn leaf_size).
        // Only speed and memory depend on it: the neighbors found are the same for every value.
        public static int NormLeafSize(int leafSize) => leafSize >= 1 ? leafSize : DefaultLeafSize;

        public static string NormAlgorithm(string a) => (a ?? "").Trim().ToLowerInvariant().Replace(" ", "_").Replace("-", "_") switch
        {
            "kd_tree" or "kdtree" or "kd" => "kd_tree",
            "ball_tree" or "balltree" or "ball" => "ball_tree",
            _ => "brute"
        };
        public static string AlgorithmLabel(string a) => NormAlgorithm(a) switch { "kd_tree" => "KD Tree", "ball_tree" => "Ball Tree", _ => "Brute force" };

        private readonly double[][] X;
        private readonly int nFeat, metric, leafSize;
        private readonly string algo;
        private readonly bool useTree;
        // Tree nodes (array form). Each node covers idx[start..end).
        private int[] idx;
        private readonly List<int> nStart = new(), nEnd = new(), nLeft = new(), nRight = new();
        private readonly List<double[]> nLo = new(), nHi = new(), nCenter = new();
        private readonly List<double> nRadius = new();

        public string Algorithm => algo;
        public int LeafSize => leafSize;
        public int NodeCount => nStart.Count;   // tree nodes built (0 for brute force)

        private KnnSearch(double[][] X, string metric, string algorithm, int leafSize)
        {
            this.X = X ?? Array.Empty<double[]>();
            this.metric = Knn.MetricCode(metric);
            algo = NormAlgorithm(algorithm);
            this.leafSize = NormLeafSize(leafSize);
            nFeat = this.X.Length > 0 ? this.X[0].Length : 0;
            // Rows with missing / infinite values have no meaningful position in a tree: use brute force then.
            useTree = algo != "brute" && this.X.Length > 0 && this.X.All(r => r != null && r.Length == nFeat && r.All(double.IsFinite));
            if (useTree)
            {
                idx = Enumerable.Range(0, this.X.Length).ToArray();
                BuildNode(0, idx.Length);
            }
        }

        public static KnnSearch Build(double[][] X, string metric, string algorithm, int leafSize = DefaultLeafSize) =>
            new KnnSearch(X, metric, algorithm, leafSize);

        // ---------------- build ----------------
        private int BuildNode(int start, int end)
        {
            int id = nStart.Count;
            var lo = new double[nFeat]; var hi = new double[nFeat]; var c = new double[nFeat];
            for (int j = 0; j < nFeat; j++) { lo[j] = double.PositiveInfinity; hi[j] = double.NegativeInfinity; }
            for (int p = start; p < end; p++)
            {
                var r = X[idx[p]];
                for (int j = 0; j < nFeat; j++) { double v = r[j]; if (v < lo[j]) lo[j] = v; if (v > hi[j]) hi[j] = v; c[j] += v; }
            }
            for (int j = 0; j < nFeat; j++) c[j] /= (end - start);
            double rad = 0;
            for (int p = start; p < end; p++) { double d = Knn.Distance(c, X[idx[p]], nFeat, metric); if (d > rad) rad = d; }
            nStart.Add(start); nEnd.Add(end); nLeft.Add(-1); nRight.Add(-1);
            nLo.Add(lo); nHi.Add(hi); nCenter.Add(c); nRadius.Add(rad);

            if (end - start <= leafSize) return id;
            // Split on the feature with the widest spread, at the median.
            int dim = 0; double spread = -1;
            for (int j = 0; j < nFeat; j++) if (hi[j] - lo[j] > spread) { spread = hi[j] - lo[j]; dim = j; }
            if (!(spread > 0)) return id;   // all rows identical: keep as one leaf
            Array.Sort(idx, start, end - start, Comparer<int>.Create((a, b) =>
            {
                int cmp = X[a][dim].CompareTo(X[b][dim]);
                return cmp != 0 ? cmp : a.CompareTo(b);
            }));
            int mid = start + (end - start) / 2;
            int left = BuildNode(start, mid);
            int right = BuildNode(mid, end);
            nLeft[id] = left; nRight[id] = right;
            return id;
        }

        // Smallest possible distance from x to any row inside the node. Never larger than the true
        // distance, so pruning never drops a real neighbor.
        private double LowerBound(int node, double[] x)
        {
            if (algo == "kd_tree")
            {
                // Distance to the node's bounding box, computed with the same arithmetic as the
                // row distance (each per-feature gap is <= the real one), so it is exact in floating point.
                var lo = nLo[node]; var hi = nHi[node];
                double acc = 0;
                for (int j = 0; j < nFeat; j++)
                {
                    double q = x[j], e = q < lo[j] ? lo[j] - q : (q > hi[j] ? q - hi[j] : 0);
                    switch (metric)
                    {
                        case 1: acc += e; break;
                        case 2: if (e > acc) acc = e; break;
                        default: acc += e * e; break;
                    }
                }
                return metric == 0 ? Math.Sqrt(acc) : acc;
            }
            // Ball tree: triangle inequality d(x, row) >= d(x, center) - radius. A tiny margin covers rounding.
            double dc = Knn.Distance(x, nCenter[node], nFeat, metric), r = nRadius[node];
            return dc - r - 1e-9 * (dc + r);
        }

        // ---------------- query ----------------
        // The k nearest training rows to x, ordered by distance, then by training row.
        public (double dist, int i)[] Query(double[] x, int k)
        {
            int n = X.Length;
            if (n == 0) return Array.Empty<(double, int)>();
            k = Math.Min(n, Math.Max(1, k));
            if (!useTree || x == null || x.Length < nFeat || !x.All(double.IsFinite)) return Knn.BruteNeighbors(X, x, k, metric);

            var best = new (double dist, int i)[k];
            int count = 0;
            void Offer(double d, int i)
            {
                if (count == k && !Less(d, i, best[k - 1].dist, best[k - 1].i)) return;
                int p = count < k ? count++ : k - 1;
                while (p > 0 && Less(d, i, best[p - 1].dist, best[p - 1].i)) { best[p] = best[p - 1]; p--; }
                best[p] = (d, i);
            }
            void Visit(int node, double lb)
            {
                // Keep a node whose bound equals the current k-th distance: it may hold a tie with an earlier row.
                if (count == k && lb > best[k - 1].dist) return;
                int l = nLeft[node];
                if (l < 0)
                {
                    for (int p = nStart[node]; p < nEnd[node]; p++) { int i = idx[p]; Offer(Knn.Distance(x, X[i], nFeat, metric), i); }
                    return;
                }
                int r = nRight[node];
                double bl = LowerBound(l, x), br = LowerBound(r, x);
                if (bl <= br) { Visit(l, bl); Visit(r, br); } else { Visit(r, br); Visit(l, bl); }
            }
            Visit(0, LowerBound(0, x));
            return best;
        }

        private static bool Less(double d1, int i1, double d2, int i2) => d1 < d2 || (d1 == d2 && i1 < i2);
    }
}
