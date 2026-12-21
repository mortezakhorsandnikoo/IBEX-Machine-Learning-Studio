using System;
using System.Collections.Generic;

namespace ArchiAI.ML
{
    // Feature scaling chosen inside each model (it replaced the old Preprocessing "Normalize" step).
    // The statistics are fitted on the TRAINING rows only and applied unchanged to the validation,
    // test and new rows, so no information from those rows reaches the model (no data leakage).
    public enum ScalingMethod { None = 0, ZScore = 1, MinMax = 2, MaxAbs = 3 }

    public static class FeatureScaling
    {
        // Combo box items, in enum order.
        public static readonly string[] Choices =
        {
            "None (use the data as prepared)",
            "Z-score (mean 0, std 1)",
            "Min-Max (0 to 1)",
            "Max-Abs (−1 to 1)"
        };

        public static string Label(ScalingMethod m) => m switch
        {
            ScalingMethod.ZScore => "Z-score",
            ScalingMethod.MinMax => "Min-Max",
            ScalingMethod.MaxAbs => "Max-Abs",
            _ => "None"
        };

        public static ScalingMethod FromIndex(int i) =>
            i >= 0 && i <= (int)ScalingMethod.MaxAbs ? (ScalingMethod)i : ScalingMethod.None;

        // Fits x' = (x - offset) / scale on the given rows. value(row, feature) reads one cell.
        // None gives offset 0 / scale 1 (data unchanged). A constant column gets scale 1, like scikit-learn.
        // A column with only 0 and 1 on the training rows (one-hot / yes-no) also keeps offset 0 / scale 1.
        //   Z-score: offset = mean, scale = population std (ddof 0, scikit-learn StandardScaler)
        //   Min-Max: offset = min,  scale = max - min       (MinMaxScaler)
        //   Max-Abs: offset = 0,    scale = max |x|         (MaxAbsScaler)
        public static void Fit(int features, IReadOnlyList<int> rows, Func<int, int, double> value,
            ScalingMethod method, out double[] offset, out double[] scale)
        {
            offset = new double[features];
            scale = new double[features];
            for (int j = 0; j < features; j++) scale[j] = 1.0;
            if (method == ScalingMethod.None || rows == null || rows.Count == 0) return;
            int n = rows.Count;
            for (int j = 0; j < features; j++)
            {
                // 0/1 columns (one-hot dummies, yes/no flags) are left as they are, like scikit-learn's
                // ColumnTransformer passthrough: z-scoring them would turn a rare category into a large value
                // (e.g. 0 / 1 -> -0.3 / 3.3), which overweights it in distance-based models (KNN, K-Means, SVM)
                // and makes coefficients harder to read.
                if (IsBinary(rows, value, j)) continue;
                double o = 0, s = 1;
                switch (method)
                {
                    case ScalingMethod.ZScore:
                    {
                        double mu = 0;
                        for (int r = 0; r < n; r++) mu += value(rows[r], j);
                        mu /= n;
                        double sq = 0;
                        for (int r = 0; r < n; r++) { double d = value(rows[r], j) - mu; sq += d * d; }
                        o = mu; s = Math.Sqrt(sq / n);
                        break;
                    }
                    case ScalingMethod.MinMax:
                    {
                        double lo = double.PositiveInfinity, hi = double.NegativeInfinity;
                        for (int r = 0; r < n; r++) { double v = value(rows[r], j); if (v < lo) lo = v; if (v > hi) hi = v; }
                        o = lo; s = hi - lo;
                        break;
                    }
                    case ScalingMethod.MaxAbs:
                    {
                        double mx = 0;
                        for (int r = 0; r < n; r++) mx = Math.Max(mx, Math.Abs(value(rows[r], j)));
                        o = 0; s = mx;
                        break;
                    }
                }
                if (double.IsNaN(s) || s < 1e-12) s = 1.0;   // constant column (an overflow stays visible as ∞)
                offset[j] = o;
                scale[j] = s;
            }
        }

        // True when every value of feature j on the given rows is exactly 0 or 1.
        public static bool IsBinary(IReadOnlyList<int> rows, Func<int, int, double> value, int j)
        {
            if (rows == null || rows.Count == 0) return false;
            for (int r = 0; r < rows.Count; r++)
            {
                double v = value(rows[r], j);
                if (v != 0.0 && v != 1.0) return false;
            }
            return true;
        }

        // All rows 0..count-1.
        public static int[] AllRows(int count)
        {
            var r = new int[count];
            for (int i = 0; i < count; i++) r[i] = i;
            return r;
        }

        public static double[] Apply(double[] x, double[] offset, double[] scale)
        {
            var o = new double[x.Length];
            for (int j = 0; j < x.Length; j++) o[j] = (x[j] - offset[j]) / scale[j];
            return o;
        }

        public static double[][] ApplyAll(double[][] X, double[] offset, double[] scale)
        {
            var o = new double[X.Length][];
            for (int i = 0; i < X.Length; i++) o[i] = Apply(X[i], offset, scale);
            return o;
        }
    }
}
