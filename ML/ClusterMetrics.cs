using System;
using System.Collections.Generic;
using System.Linq;

namespace ArchiAI.ML
{
    // Scores for comparing clusterings (scikit-learn definitions).
    // Internal (no labels needed), on the rows as clustered, Euclidean distance, noise rows (-1) left out:
    //   Davies–Bouldin (lower = better, 0 is best), Calinski–Harabasz (higher = better).
    // External, against a label column kept aside in Preprocessing (rows without a value left out;
    // DBSCAN noise counts as one more group, as scikit-learn does):
    //   Adjusted Rand Index (1 = same grouping, about 0 = random), Normalized Mutual Information (0..1).
    public static class ClusterMetrics
    {
        public static double DaviesBouldin(double[][] X, int[] labels)
        {
            var (ids, members) = Groups(X, labels);
            int k = ids.Length;
            if (k < 2) return double.NaN;
            var centers = members.Select(m => Mean(X, m)).ToArray();
            var scatter = members.Select((m, c) => m.Average(i => Dist(X[i], centers[c]))).ToArray();
            double sum = 0;
            for (int i = 0; i < k; i++)
            {
                double worst = 0;
                for (int j = 0; j < k; j++)
                {
                    if (j == i) continue;
                    double d = Dist(centers[i], centers[j]);
                    double r = d > 0 ? (scatter[i] + scatter[j]) / d : double.PositiveInfinity;
                    if (r > worst) worst = r;
                }
                sum += worst;
            }
            return sum / k;
        }

        public static double CalinskiHarabasz(double[][] X, int[] labels)
        {
            var (ids, members) = Groups(X, labels);
            int k = ids.Length, n = members.Sum(m => m.Length);
            if (k < 2 || n <= k) return double.NaN;
            var all = Mean(X, members.SelectMany(m => m).ToArray());
            double between = 0, within = 0;
            for (int c = 0; c < k; c++)
            {
                var center = Mean(X, members[c]);
                between += members[c].Length * Dist2(center, all);
                foreach (int i in members[c]) within += Dist2(X[i], center);
            }
            return within == 0 ? double.PositiveInfinity : between / (k - 1) / (within / (n - k));
        }

        public static double AdjustedRand(int[] clusters, string[] truth)
        {
            var (table, rowSums, colSums, n) = Contingency(clusters, truth);
            if (n < 2) return double.NaN;
            static double C2(double x) => x * (x - 1) / 2;
            double index = table.Values.Sum(v => C2(v));
            double a = rowSums.Values.Sum(v => C2(v)), b = colSums.Values.Sum(v => C2(v));
            double expected = a * b / C2(n), max = (a + b) / 2;
            return max - expected == 0 ? 1.0 : (index - expected) / (max - expected);
        }

        public static double NormalizedMutualInfo(int[] clusters, string[] truth)
        {
            var (table, rowSums, colSums, n) = Contingency(clusters, truth);
            if (n == 0) return double.NaN;
            double hU = Entropy(rowSums.Values, n), hV = Entropy(colSums.Values, n);
            if (hU == 0 && hV == 0) return 1.0;
            double mi = 0;
            foreach (var ((r, c), v) in table)
                mi += v / (double)n * Math.Log((double)n * v / ((double)rowSums[r] * colSums[c]));
            double denom = (hU + hV) / 2;
            return denom <= 0 ? 0 : Math.Max(0, mi / denom);
        }

        private static double Entropy(IEnumerable<int> counts, int n) =>
            -counts.Where(c => c > 0).Sum(c => c / (double)n * Math.Log(c / (double)n));

        private static (Dictionary<(int, string), int> table, Dictionary<int, int> rows, Dictionary<string, int> cols, int n)
            Contingency(int[] clusters, string[] truth)
        {
            if (clusters == null || truth == null || clusters.Length != truth.Length)
                throw new ArgumentException("Cluster labels and true labels must have the same number of rows.");
            var table = new Dictionary<(int, string), int>();
            var rows = new Dictionary<int, int>();
            var cols = new Dictionary<string, int>(StringComparer.Ordinal);
            int n = 0;
            for (int i = 0; i < clusters.Length; i++)
            {
                if (CsvText.IsMissingToken(truth[i])) continue;
                string t = truth[i].Trim();
                int c = clusters[i];
                table[(c, t)] = table.GetValueOrDefault((c, t)) + 1;
                rows[c] = rows.GetValueOrDefault(c) + 1;
                cols[t] = cols.GetValueOrDefault(t) + 1;
                n++;
            }
            return (table, rows, cols, n);
        }

        private static (int[] ids, int[][] members) Groups(double[][] X, int[] labels)
        {
            if (X == null || labels == null || X.Length != labels.Length) return (Array.Empty<int>(), Array.Empty<int[]>());
            var ids = labels.Where(l => l >= 0).Distinct().OrderBy(l => l).ToArray();
            var members = ids.Select(id => Enumerable.Range(0, labels.Length).Where(i => labels[i] == id).ToArray()).ToArray();
            return (ids, members);
        }

        private static double[] Mean(double[][] X, int[] rows)
        {
            var m = new double[X[rows[0]].Length];
            foreach (int i in rows) for (int j = 0; j < m.Length; j++) m[j] += X[i][j];
            for (int j = 0; j < m.Length; j++) m[j] /= rows.Length;
            return m;
        }

        private static double Dist2(double[] a, double[] b) { double s = 0; for (int j = 0; j < a.Length; j++) { double d = a[j] - b[j]; s += d * d; } return s; }
        private static double Dist(double[] a, double[] b) => Math.Sqrt(Dist2(a, b));
    }
}
