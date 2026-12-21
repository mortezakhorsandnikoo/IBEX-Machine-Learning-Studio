using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;

namespace ArchiAI.ML
{
    // Finds skewed numeric columns and the transform that makes each one most symmetric.
    // Skewness is the adjusted Fisher-Pearson coefficient G1 (the same number as pandas .skew() and Excel SKEW).
    // |G1| < 0.5: roughly symmetric, 0.5 to 1: moderately skewed, 1 or more: highly skewed.
    public enum SkewTransformKind { None, Log, Log1p, ShiftedLog, Sqrt, ShiftedSqrt, CubeRoot, Reciprocal, Square, ReflectedLog, BoxCox, YeoJohnson }

    public enum SkewLevel { Symmetric, Moderate, High }

    public sealed class ColumnTransform
    {
        public SkewTransformKind Kind { get; init; }
        public double Shift { get; init; }    // added before log/sqrt, or the reflection point (max + 1) for ReflectedLog
        public double Lambda { get; init; }   // Box-Cox / Yeo-Johnson power
        public double SkewAfter { get; set; }

        public bool ReversesOrder => Kind == SkewTransformKind.Reciprocal || Kind == SkewTransformKind.ReflectedLog;
        // Fitted power transforms are the last choice: a plain log or root is easier to explain and to undo.
        public bool IsFittedPower => Kind == SkewTransformKind.BoxCox || Kind == SkewTransformKind.YeoJohnson;

        public double Apply(double x)
        {
            switch (Kind)
            {
                case SkewTransformKind.Log: return Math.Log(x);
                case SkewTransformKind.Log1p: return Math.Log(x + 1);
                case SkewTransformKind.ShiftedLog: return Math.Log(x + Shift);
                case SkewTransformKind.Sqrt: return Math.Sqrt(x);
                case SkewTransformKind.ShiftedSqrt: return Math.Sqrt(x + Shift);
                case SkewTransformKind.CubeRoot: return Math.Cbrt(x);
                case SkewTransformKind.Reciprocal: return 1.0 / x;
                case SkewTransformKind.Square: return x * x;
                case SkewTransformKind.ReflectedLog: return Math.Log(Shift - x);
                case SkewTransformKind.BoxCox: return SkewTransforms.BoxCox(x, Lambda);
                case SkewTransformKind.YeoJohnson: return SkewTransforms.YeoJohnson(x, Lambda);
                default: return x;
            }
        }

        // Name of the new column, e.g. log_price. Letters, digits and _ only: column names become binding paths in the grids.
        public string ColumnName(string column)
        {
            string prefix = Kind switch
            {
                SkewTransformKind.Log or SkewTransformKind.ShiftedLog => "log",
                SkewTransformKind.Log1p => "log1p",
                SkewTransformKind.Sqrt or SkewTransformKind.ShiftedSqrt => "sqrt",
                SkewTransformKind.CubeRoot => "cbrt",
                SkewTransformKind.Reciprocal => "inv",
                SkewTransformKind.Square => "sq",
                SkewTransformKind.ReflectedLog => "reflog",
                SkewTransformKind.BoxCox => "boxcox",
                SkewTransformKind.YeoJohnson => "yeojohnson",
                _ => ""
            };
            return prefix.Length == 0 ? column : prefix + "_" + column;
        }

        // Formula as shown to the user, e.g. "log(x + 3.5)"; FormulaOf("price") writes the column name instead of x.
        public string Formula => FormulaOf("x");

        public string FormulaOf(string x)
        {
            string s = Shift.ToString("G4", CultureInfo.InvariantCulture);
            string l = Lambda.ToString("0.###", CultureInfo.InvariantCulture);
            return Kind switch
            {
                SkewTransformKind.Log => $"log({x})",
                SkewTransformKind.Log1p => $"log({x} + 1)",
                SkewTransformKind.ShiftedLog => $"log({x} + {s})",
                SkewTransformKind.Sqrt => $"√{x}",
                SkewTransformKind.ShiftedSqrt => $"√({x} + {s})",
                SkewTransformKind.CubeRoot => $"∛{x}",
                SkewTransformKind.Reciprocal => $"1 / {x}",
                SkewTransformKind.Square => $"{x}²",
                SkewTransformKind.ReflectedLog => $"log({s} − {x})",
                SkewTransformKind.BoxCox => $"Box-Cox({x}, λ = {l})",
                SkewTransformKind.YeoJohnson => $"Yeo-Johnson({x}, λ = {l})",
                _ => x
            };
        }

        public string Label => IsFittedPower ? (Kind == SkewTransformKind.BoxCox ? "Box-Cox" : "Yeo-Johnson") + ", λ from training rows (here ≈ " + Lambda.ToString("0.##", CultureInfo.InvariantCulture) + ")"
            : Formula + (ReversesOrder ? "  (reverses order)" : "");
    }

    public sealed class SkewColumn
    {
        public string Name { get; init; }
        public int Count { get; init; }
        public double Skew { get; init; }
        public SkewLevel Level { get; init; }
        public string SkipReason { get; init; }                 // binary / constant / category codes: not transformed
        public List<ColumnTransform> Candidates { get; init; } = new();
        public ColumnTransform Recommended { get; init; }         // null when nothing makes it more symmetric
    }

    public static class SkewTransforms
    {
        public const double ModerateSkew = 0.5;
        public const double HighSkew = 1.0;

        public static SkewLevel LevelOf(double g1) =>
            Math.Abs(g1) >= HighSkew ? SkewLevel.High : Math.Abs(g1) >= ModerateSkew ? SkewLevel.Moderate : SkewLevel.Symmetric;

        // Adjusted Fisher-Pearson skewness G1 = sqrt(n(n-1)) / (n-2) * m3 / m2^1.5 (pandas, Excel SKEW).
        public static double Skewness(IReadOnlyList<double> x)
        {
            int n = x.Count;
            if (n < 3) return 0;
            double mean = 0; for (int i = 0; i < n; i++) mean += x[i]; mean /= n;
            double m2 = 0, m3 = 0;
            for (int i = 0; i < n; i++) { double d = x[i] - mean; m2 += d * d; m3 += d * d * d; }
            m2 /= n; m3 /= n;
            if (m2 <= 1e-300 || m2 <= 1e-24 * mean * mean) return 0;
            double g1 = m3 / Math.Pow(m2, 1.5);
            return Math.Sqrt(n * (n - 1.0)) / (n - 2.0) * g1;
        }

        public static double BoxCox(double x, double lambda) =>
            Math.Abs(lambda) < 1e-12 ? Math.Log(x) : (Math.Pow(x, lambda) - 1) / lambda;

        public static double YeoJohnson(double x, double lambda)
        {
            if (x >= 0) return Math.Abs(lambda) < 1e-12 ? Math.Log(x + 1) : (Math.Pow(x + 1, lambda) - 1) / lambda;
            return Math.Abs(lambda - 2) < 1e-12 ? -Math.Log(1 - x) : -(Math.Pow(1 - x, 2 - lambda) - 1) / (2 - lambda);
        }

        // Maximum-likelihood λ (as scipy.stats.boxcox / yeojohnson and sklearn PowerTransformer):
        // a grid over [-10, 10], then golden-section search around the best grid point.
        private static double FitLambda(IReadOnlyList<double> x, Func<IReadOnlyList<double>, double, double> logLik)
        {
            const double lo = -10, hi = 10, step = 0.25;
            double bestL = 1, bestV = double.NegativeInfinity;
            for (double l = lo; l <= hi + 1e-9; l += step)
            {
                double v = logLik(x, l);
                if (v > bestV) { bestV = v; bestL = l; }
            }
            double a = Math.Max(lo, bestL - step), b = Math.Min(hi, bestL + step);
            double g = (Math.Sqrt(5) - 1) / 2;
            double c = b - g * (b - a), d = a + g * (b - a);
            double fc = logLik(x, c), fd = logLik(x, d);
            for (int i = 0; i < 60 && b - a > 1e-6; i++)
            {
                if (fc > fd) { b = d; d = c; fd = fc; c = b - g * (b - a); fc = logLik(x, c); }
                else { a = c; c = d; fc = fd; d = a + g * (b - a); fd = logLik(x, d); }
            }
            double best = (a + b) / 2;
            return logLik(x, best) >= bestV ? best : bestL;
        }

        private static double LogVariance(IReadOnlyList<double> x, Func<double, double> f)
        {
            int n = x.Count; double mean = 0;
            var y = new double[n];
            for (int i = 0; i < n; i++) { y[i] = f(x[i]); if (!double.IsFinite(y[i])) return double.NaN; mean += y[i]; }
            mean /= n;
            double v = 0; for (int i = 0; i < n; i++) v += (y[i] - mean) * (y[i] - mean);
            v /= n;
            return v > 0 ? Math.Log(v) : double.NaN;
        }

        private static double BoxCoxLogLikelihood(IReadOnlyList<double> x, double lambda)
        {
            double lv = LogVariance(x, v => BoxCox(v, lambda));
            if (double.IsNaN(lv)) return double.NegativeInfinity;
            double sumLog = 0; for (int i = 0; i < x.Count; i++) sumLog += Math.Log(x[i]);
            return (lambda - 1) * sumLog - x.Count / 2.0 * lv;
        }

        private static double YeoJohnsonLogLikelihood(IReadOnlyList<double> x, double lambda)
        {
            double lv = LogVariance(x, v => YeoJohnson(v, lambda));
            if (double.IsNaN(lv)) return double.NegativeInfinity;
            double s = 0; for (int i = 0; i < x.Count; i++) s += Math.Sign(x[i]) * Math.Log(Math.Abs(x[i]) + 1);
            return (lambda - 1) * s - x.Count / 2.0 * lv;
        }

        // λ of a Box-Cox / Yeo-Johnson transform for these values (the model pages call this with training rows only).
        public static double FitPowerLambda(IReadOnlyList<double> values, SkewTransformKind kind)
        {
            if (values.Count < 3) return 1;
            IReadOnlyList<double> fit = values;
            if (values.Count > 5000)
            {
                var sorted = values.OrderBy(v => v).ToArray();
                fit = Enumerable.Range(0, 5000).Select(i => sorted[(int)((long)i * (sorted.Length - 1) / 4999)]).ToArray();
            }
            return kind == SkewTransformKind.BoxCox ? FitLambda(fit, BoxCoxLogLikelihood) : FitLambda(fit, YeoJohnsonLogLikelihood);
        }

        // Every transform that is defined on these values, with the skewness it leaves.
        public static List<ColumnTransform> Candidates(IReadOnlyList<double> x)
        {
            double min = x.Min();
            double skew = Skewness(x);
            var list = new List<ColumnTransform>();
            if (skew >= 0)
            {
                // Right (positive) skew: compress the long right tail.
                // Only transforms without a constant learned from the data: nothing leaks from the test rows.
                // (A shift such as log(x + 1 − min) would use the minimum of every row; Yeo-Johnson covers negative values.)
                if (min > 0) list.Add(new ColumnTransform { Kind = SkewTransformKind.Log });
                else if (min == 0) list.Add(new ColumnTransform { Kind = SkewTransformKind.Log1p });
                if (min >= 0) list.Add(new ColumnTransform { Kind = SkewTransformKind.Sqrt });
                list.Add(new ColumnTransform { Kind = SkewTransformKind.CubeRoot });
                if (min > 0) list.Add(new ColumnTransform { Kind = SkewTransformKind.Reciprocal });
            }
            else
            {
                // Left (negative) skew: stretch the right side (mirroring with log(max + 1 − x) would use the
                // maximum of every row, so it is not offered; Box-Cox / Yeo-Johnson handle left skew too).
                if (min >= 0) list.Add(new ColumnTransform { Kind = SkewTransformKind.Square });
            }
            // Box-Cox / Yeo-Johnson: λ here is only a preview on all rows. The models learn their own λ from their
            // training rows (each fold), so these two are never written into the data.
            if (min > 0) list.Add(new ColumnTransform { Kind = SkewTransformKind.BoxCox, Lambda = FitPowerLambda(x, SkewTransformKind.BoxCox) });
            list.Add(new ColumnTransform { Kind = SkewTransformKind.YeoJohnson, Lambda = FitPowerLambda(x, SkewTransformKind.YeoJohnson) });

            var y = new double[x.Count];
            foreach (var t in list)
            {
                bool ok = true;
                for (int i = 0; i < y.Length && ok; i++) { y[i] = t.Apply(x[i]); ok = double.IsFinite(y[i]); }
                t.SkewAfter = ok ? Skewness(y) : double.NaN;
            }
            return list.Where(t => double.IsFinite(t.SkewAfter)).ToList();
        }

        // The suggestion: the simple transform (log, root, square, ...) that leaves the least skewness, unless only a
        // fitted Box-Cox / Yeo-Johnson power gets the column close to symmetric. Null when nothing reduces |skew|.
        public static ColumnTransform Recommend(double skew, IEnumerable<ColumnTransform> candidates)
        {
            var better = candidates.Where(t => Math.Abs(t.SkewAfter) < Math.Abs(skew) - 1e-9).ToList();
            if (better.Count == 0) return null;
            var best = better.OrderBy(t => Math.Abs(t.SkewAfter)).First();
            var simple = better.Where(t => !t.IsFittedPower).OrderBy(t => Math.Abs(t.SkewAfter)).FirstOrDefault();
            if (simple != null && Math.Abs(simple.SkewAfter) <= Math.Max(ModerateSkew, Math.Abs(best.SkewAfter) + 0.15)) return simple;
            return best;
        }

        // skip: column names that hold category codes (encoded / one-hot), which are never transformed.
        public static SkewColumn Analyze(string name, IReadOnlyList<double> values, ISet<string> skip = null)
        {
            var x = values.Where(double.IsFinite).ToArray();
            double skew = Skewness(x);
            string reason = x.Length < 3 ? "too few values"
                : skip != null && skip.Contains(name) ? "category codes"
                : x.Distinct().Take(3).Count() <= 2 ? (x.Distinct().Count() == 1 ? "constant" : "two values only (binary)")
                : null;
            if (reason != null)
                return new SkewColumn { Name = name, Count = x.Length, Skew = skew, Level = LevelOf(skew), SkipReason = reason };
            var candidates = LevelOf(skew) == SkewLevel.Symmetric ? new List<ColumnTransform>() : Candidates(x);
            return new SkewColumn
            {
                Name = name, Count = x.Length, Skew = skew, Level = LevelOf(skew),
                Candidates = candidates, Recommended = Recommend(skew, candidates)
            };
        }

        // Numeric values of every numeric column, read from all cells (rows with a gap elsewhere included),
        // so a shift computed here also covers every cell that Apply will change.
        public static List<SkewColumn> Analyze(MLDataset ds, ISet<string> skip = null)
        {
            var result = new List<SkewColumn>();
            if (ds == null) return result;
            for (int c = 0; c < ds.ColCount; c++)
                result.Add(Analyze(ds.Headers[c], ColumnValues(ds, c), skip));
            return result;
        }

        public static double[] ColumnValues(MLDataset ds, int col)
        {
            if (ds.RawRows == null || ds.SourceIndex == null || col >= ds.SourceIndex.Length) return ds.GetColumn(col);
            int src = ds.SourceIndex[col];
            var list = new List<double>(ds.RawRows.Length);
            foreach (var r in ds.RawRows)
                if (src < r.Length && TryParse(r[src], out double v)) list.Add(v);
            return list.ToArray();
        }

        public static bool TryParse(string cell, out double v)
        {
            v = 0;
            if (string.IsNullOrWhiteSpace(cell)) return false;
            return double.TryParse(cell.Trim().Trim('"'), NumberStyles.Any, CultureInfo.InvariantCulture, out v) && double.IsFinite(v);
        }

        // Transforms one CSV cell; empty / NA / text cells are left as they are.
        public static string ApplyToCell(ColumnTransform t, string cell)
        {
            if (!TryParse(cell, out double v)) return cell;
            double y = t.Apply(v);
            return double.IsFinite(y) ? y.ToString("R", CultureInfo.InvariantCulture) : "";
        }
    }
}
