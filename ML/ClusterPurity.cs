using System;
using System.Collections.Generic;
using System.Linq;

namespace ArchiAI.ML
{
    // Purity of a clustering against known classes: each cluster is matched with its most frequent
    // true class, and purity = (rows in their cluster's majority class) / (rows scored).
    // Rows without a true value are left out. DBSCAN noise (cluster -1) belongs to no cluster, so
    // noise rows are scored but never count as matched.
    public sealed class PurityResult
    {
        public string ColumnName { get; init; }
        public double Purity { get; init; }
        public int Scored { get; init; }            // rows with a true value (noise included)
        public int Matched { get; init; }           // rows in their cluster's majority class
        public int MissingLabels { get; init; }     // rows left out: no true value
        public int Noise { get; init; }             // scored noise rows (never matched)
        public string[] Classes { get; init; }      // distinct true values, sorted
        public int[] ClusterIds { get; init; }      // clusters, ascending (noise not included)
        public int[,] Counts { get; init; }         // [cluster, class] row counts
        public string[] Majority { get; init; }     // majority class per cluster (ties: first in sort order)
        public int[] MajorityCount { get; init; }
        public int[] ClusterSize { get; init; }     // scored rows per cluster
    }

    public static class ClusterPurity
    {
        public static PurityResult Compute(int[] clusters, string[] truth, string columnName = null)
        {
            if (clusters == null || truth == null) throw new ArgumentNullException(clusters == null ? nameof(clusters) : nameof(truth));
            if (clusters.Length != truth.Length) throw new ArgumentException("Cluster labels and true labels must have the same number of rows.");

            var keys = truth.Select(t => CsvText.IsMissingToken(t) ? null : t.Trim()).ToArray();
            var classes = keys.Where(k => k != null).Distinct(StringComparer.Ordinal).OrderBy(k => k, NaturalOrder).ToArray();
            var classIndex = classes.Select((c, i) => (c, i)).ToDictionary(p => p.c, p => p.i, StringComparer.Ordinal);
            var ids = clusters.Where((c, i) => c >= 0 && keys[i] != null).Distinct().OrderBy(c => c).ToArray();
            var clusterIndex = ids.Select((c, i) => (c, i)).ToDictionary(p => p.c, p => p.i);

            var counts = new int[ids.Length, classes.Length];
            int scored = 0, missing = 0, noise = 0;
            for (int i = 0; i < clusters.Length; i++)
            {
                if (keys[i] == null) { missing++; continue; }
                scored++;
                if (clusters[i] < 0) { noise++; continue; }
                counts[clusterIndex[clusters[i]], classIndex[keys[i]]]++;
            }

            var majority = new string[ids.Length];
            var majorityCount = new int[ids.Length];
            var size = new int[ids.Length];
            int matched = 0;
            for (int c = 0; c < ids.Length; c++)
            {
                int best = -1;
                for (int k = 0; k < classes.Length; k++)
                {
                    size[c] += counts[c, k];
                    if (best < 0 || counts[c, k] > counts[c, best]) best = k;
                }
                majority[c] = best >= 0 ? classes[best] : null;
                majorityCount[c] = best >= 0 ? counts[c, best] : 0;
                matched += majorityCount[c];
            }

            return new PurityResult
            {
                ColumnName = columnName,
                Purity = scored == 0 ? double.NaN : (double)matched / scored,
                Scored = scored, Matched = matched, MissingLabels = missing, Noise = noise,
                Classes = classes, ClusterIds = ids, Counts = counts,
                Majority = majority, MajorityCount = majorityCount, ClusterSize = size
            };
        }

        // Numbers sort by value (2 before 10), text alphabetically.
        private static readonly IComparer<string> NaturalOrder = Comparer<string>.Create((a, b) =>
        {
            bool na = double.TryParse(a, System.Globalization.NumberStyles.Any, System.Globalization.CultureInfo.InvariantCulture, out double x);
            bool nb = double.TryParse(b, System.Globalization.NumberStyles.Any, System.Globalization.CultureInfo.InvariantCulture, out double y);
            if (na && nb) { int c = x.CompareTo(y); return c != 0 ? c : string.CompareOrdinal(a, b); }
            if (na != nb) return na ? -1 : 1;
            int t = string.Compare(a, b, StringComparison.OrdinalIgnoreCase);
            return t != 0 ? t : string.CompareOrdinal(a, b);
        });
    }
}
