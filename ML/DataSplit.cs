using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;

namespace ArchiAI.ML
{
    // Train / validation / test shares typed by the user, e.g. "70/15/15" or "80/20" (no validation).
    public readonly record struct SplitRatios(double Train, double Validation, double Test)
    {
        public static readonly SplitRatios Default = new(0.8, 0, 0.2);
        public bool HasValidation => Validation > 0;
        public bool HasTest => Test > 0;

        public override string ToString()
        {
            string P(double v) => Math.Round(v * 100, 1).ToString("0.#", CultureInfo.InvariantCulture);
            return $"{P(Train)}/{P(Validation)}/{P(Test)}";
        }

        // Accepts 2 or 3 numbers separated by '/', ',', ';', ':' or spaces, in percent or as fractions.
        // Two numbers = train/test. The parts must add up to 100 (or 1). Train must be positive.
        public static bool TryParse(string text, out SplitRatios ratios, out string error)
        {
            ratios = Default; error = null;
            var parts = (text ?? "").Split(new[] { '/', ',', ';', ':', ' ', '\t' }, StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length < 2 || parts.Length > 3) { error = "Type 2 or 3 numbers, e.g. 80/20 or 70/15/15 (train/validation/test)."; return false; }
            var v = new double[parts.Length];
            for (int i = 0; i < parts.Length; i++)
                if (!double.TryParse(parts[i].TrimEnd('%'), NumberStyles.Float, CultureInfo.InvariantCulture, out v[i]) || v[i] < 0)
                { error = $"'{parts[i]}' is not a valid share."; return false; }
            double sum = v.Sum();
            if (Math.Abs(sum - 100) > 0.5 && Math.Abs(sum - 1) > 0.005) { error = $"The shares add up to {sum:0.##}; they must add up to 100."; return false; }
            v = v.Select(x => x / sum).ToArray();
            ratios = v.Length == 2 ? new SplitRatios(v[0], 0, v[1]) : new SplitRatios(v[0], v[1], v[2]);
            if (ratios.Train <= 0) { error = "The train share must be greater than zero."; return false; }
            return true;
        }
    }

    // Row indices of one split. Validation and Test can be empty.
    public sealed class SplitIndices
    {
        public int[] Train, Validation, Test;
        // Rows used for K-fold (everything except the test set).
        public int[] Pool => Train.Concat(Validation).ToArray();
    }

    public static class DataSplitter
    {
        public static int[] Shuffle(int n, int seed)
        {
            var idx = Enumerable.Range(0, n).ToArray();
            var rnd = new Random(seed);
            for (int i = n - 1; i > 0; i--)
            {
                int j = rnd.Next(i + 1);
                (idx[i], idx[j]) = (idx[j], idx[i]);
            }
            return idx;
        }

        // Shuffles rows with the seed, then takes train, validation and test blocks in that order.
        public static SplitIndices Split(int n, SplitRatios r, int seed)
        {
            var idx = Shuffle(n, seed);
            int nTest = r.HasTest ? Math.Max(1, (int)Math.Round(n * r.Test)) : 0;
            int nVal = r.HasValidation ? Math.Max(1, (int)Math.Round(n * r.Validation)) : 0;
            int nTrain = n - nTest - nVal;
            if (nTrain < 1)
                throw new ArgumentException($"{n} rows are too few for a {r} split: no training rows would be left.");
            return new SplitIndices
            {
                Train = idx.Take(nTrain).ToArray(),
                Validation = idx.Skip(nTrain).Take(nVal).ToArray(),
                Test = idx.Skip(nTrain + nVal).ToArray()
            };
        }

        // K folds over the given rows (already shuffled): each fold is (train, validation).
        public static List<(int[] Train, int[] Validation)> Folds(int[] pool, int k)
        {
            if (pool.Length < 2) throw new ArgumentException("K-fold needs at least two rows outside the test set.");
            k = Math.Max(2, Math.Min(k, pool.Length));
            var result = new List<(int[], int[])>();
            int size = pool.Length / k, rem = pool.Length % k, pos = 0;
            for (int f = 0; f < k; f++)
            {
                int s = size + (f < rem ? 1 : 0);
                var val = pool.Skip(pos).Take(s).ToArray();
                var set = new HashSet<int>(val);
                result.Add((pool.Where(i => !set.Contains(i)).ToArray(), val));
                pos += s;
            }
            return result;
        }
    }

    public static class RegressionScore
    {
        public static RegScores Of(double[] actual, double[] predicted)
        {
            int n = actual?.Length ?? 0;
            if (n == 0) return RegScores.None;
            double mean = actual.Average(), sse = 0, sst = 0, sae = 0;
            for (int i = 0; i < n; i++)
            {
                double e = actual[i] - predicted[i];
                sse += e * e; sae += Math.Abs(e);
                sst += (actual[i] - mean) * (actual[i] - mean);
            }
            return new RegScores(sst < 1e-12 ? double.NaN : 1 - sse / sst, double.NaN, sae / n, Math.Sqrt(sse / n));
        }
    }
}
