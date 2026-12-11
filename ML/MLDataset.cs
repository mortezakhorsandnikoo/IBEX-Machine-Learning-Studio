using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;

namespace ArchiAI.ML
{
    public class MLDataset
    {
        public string[] Headers { get; private set; }
        public double[][] Rows { get; private set; }
        public int RowCount => Rows.Length;
        public int ColCount => Headers.Length;

        // Every imported row (including text columns) exactly as it appears in the file, for the
        // Data page preview. Rows whose field count does not match the header are left out.
        public string[][] RawRows { get; private set; }
        public string[] AllHeaders { get; private set; }
        // Position of each numeric column (Headers[i]) inside AllHeaders / RawRows.
        public int[] SourceIndex { get; private set; }
        public DataQualityReport Quality { get; private set; }
        // Data-line number (0 = first line after the header) of each RawRows / Rows entry, so values
        // kept aside from the file (see HeldOutColumns) can follow the rows that remain.
        public int[] RawLine { get; private set; }
        public int[] RowLine { get; private set; }
        public int DataLineCount { get; private set; }   // non-empty lines after the header

        public static MLDataset LoadCsv(string path)
        {
            var lines = File.ReadAllLines(path).Where(l => !string.IsNullOrWhiteSpace(l)).ToArray();
            if (lines.Length < 2) throw new Exception("CSV must have header + at least 1 data row.");

            var allHeaders = CsvText.SplitLine(lines[0]).Select(h => h.Trim('"')).ToArray();
            int width = allHeaders.Length;
            var rawRows = new List<string[]>();
            var rawLine = new List<int>();          // 1-based data-row number of each kept row
            var badShapeRows = new List<int>();
            for (int i = 1; i < lines.Length; i++)
            {
                var parts = CsvText.SplitLine(lines[i]);
                if (parts.Length != width) { badShapeRows.Add(i); continue; }
                rawRows.Add(parts);
                rawLine.Add(i);
            }

            // Text columns (addresses, names, categories...) are kept for the preview and for
            // Prepare data, but only numeric columns go to the models.
            bool[] isText = CsvText.DetectTextColumns(rawRows, width);
            var numeric = Enumerable.Range(0, width).Where(j => !isText[j]).ToArray();

            var quality = new DataQualityReport
            {
                TotalRows = lines.Length - 1,
                BadShapeRows = badShapeRows.ToArray(),
                TextColumns = Enumerable.Range(0, width).Where(j => isText[j]).ToArray(),
                Columns = allHeaders.Select((h, j) => new ColumnIssue { Index = j, Name = h, IsText = isText[j] }).ToArray()
            };

            var rows = new List<double[]>();
            var rowLine = new List<int>();
            for (int r = 0; r < rawRows.Count; r++)
            {
                var raw = rawRows[r];
                var nums = new double[numeric.Length];
                bool ok = true;
                for (int k = 0; k < numeric.Length; k++)
                {
                    string v = raw[numeric[k]];
                    if (double.TryParse(v, NumberStyles.Any, CultureInfo.InvariantCulture, out nums[k])) continue;
                    ok = false;
                    var issue = quality.Columns[numeric[k]];
                    if (CsvText.IsMissingToken(v)) issue.MissingCount++;
                    else
                    {
                        issue.NonNumericCount++;
                        if (issue.ExampleRows.Count < 5) issue.ExampleRows.Add(rawLine[r]);
                        issue.ExampleValue ??= v;
                    }
                }
                if (ok) { rows.Add(nums); rowLine.Add(rawLine[r] - 1); }
            }
            foreach (int j in quality.TextColumns)
                quality.Columns[j].ExampleValue = rawRows.Select(r => r[j]).FirstOrDefault(v => !CsvText.IsMissingToken(v));
            quality.UsableRows = rows.Count;

            return new MLDataset
            {
                Headers = numeric.Select(j => allHeaders[j]).ToArray(),
                Rows = rows.ToArray(),
                RawRows = rawRows.ToArray(),
                AllHeaders = allHeaders,
                SourceIndex = numeric,
                Quality = quality,
                RawLine = rawLine.Select(i => i - 1).ToArray(),
                RowLine = rowLine.ToArray(),
                DataLineCount = lines.Length - 1
            };
        }

        // Builds an in-memory dataset (used for display copies such as de-normalized previews);
        // raw rows and the quality report are shared with `source` when given.
        public static MLDataset FromRows(string[] headers, double[][] rows, MLDataset source = null) =>
            new MLDataset
            {
                Headers = headers.ToArray(), Rows = rows,
                RawRows = source?.RawRows, AllHeaders = source?.AllHeaders,
                SourceIndex = source?.SourceIndex, Quality = source?.Quality,
                RawLine = source?.RawLine, DataLineCount = source?.DataLineCount ?? rows.Length,
                RowLine = source?.RowLine != null && source.RowLine.Length == rows.Length ? source.RowLine : null
            };

        public double[] GetColumn(int col)
        {
            return Rows.Select(r => r[col]).ToArray();
        }

        // ============ STATISTICS ============
        public double Mean(int col) => GetColumn(col).Average();

        public double Median(int col)
        {
            var sorted = GetColumn(col).OrderBy(x => x).ToArray();
            int n = sorted.Length;
            return n % 2 == 0 ? (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0 : sorted[n / 2];
        }

        public double Mode(int col)
        {
            return GetColumn(col)
                .GroupBy(x => Math.Round(x, 4))
                .OrderByDescending(g => g.Count())
                .First().Key;
        }

        public double StdDev(int col)
        {
            var data = GetColumn(col);
            double mean = data.Average();
            return Math.Sqrt(data.Select(x => (x - mean) * (x - mean)).Average());
        }

        public double Min(int col) => GetColumn(col).Min();
        public double Max(int col) => GetColumn(col).Max();
        public double Range(int col) => Max(col) - Min(col);

        public double Q1(int col)
        {
            var sorted = GetColumn(col).OrderBy(x => x).ToArray();
            return Percentile(sorted, 25);
        }

        public double Q3(int col)
        {
            var sorted = GetColumn(col).OrderBy(x => x).ToArray();
            return Percentile(sorted, 75);
        }

        public double IQR(int col) => Q3(col) - Q1(col);

        public double Skewness(int col)
        {
            var data = GetColumn(col);
            double mean = data.Average();
            double std = StdDev(col);
            if (std == 0) return 0;
            int n = data.Length;
            return data.Select(x => Math.Pow((x - mean) / std, 3)).Sum() * n / ((n - 1.0) * (n - 2.0));
        }

        public double Kurtosis(int col)
        {
            var data = GetColumn(col);
            double mean = data.Average();
            double std = StdDev(col);
            if (std == 0) return 0;
            return data.Select(x => Math.Pow((x - mean) / std, 4)).Average() - 3;
        }

        public int MissingCount(int col)
        {
            // Count from raw data
            if (RawRows == null || SourceIndex == null || col >= SourceIndex.Length) return 0;
            int src = SourceIndex[col];
            return RawRows.Count(r => string.IsNullOrWhiteSpace(r[src]) ||
                !double.TryParse(r[src], NumberStyles.Any, CultureInfo.InvariantCulture, out _));
        }

        // ============ CORRELATION MATRIX ============
        public double[,] CorrelationMatrix()
        {
            int n = ColCount;
            var mat = new double[n, n];
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    mat[i, j] = Correlation(i, j);
                }
            }
            return mat;
        }

        public double Correlation(int colA, int colB)
        {
            var a = GetColumn(colA);
            var b = GetColumn(colB);
            double meanA = a.Average(), meanB = b.Average();
            double cov = 0, varA = 0, varB = 0;
            for (int i = 0; i < a.Length; i++)
            {
                double da = a[i] - meanA, db = b[i] - meanB;
                cov += da * db;
                varA += da * da;
                varB += db * db;
            }
            double denom = Math.Sqrt(varA * varB);
            return denom == 0 ? 0 : cov / denom;
        }

        // ============ HISTOGRAM ============
        public (double[] edges, int[] counts) Histogram(int col, int bins = 20)
        {
            var data = GetColumn(col);
            double min = data.Min(), max = data.Max();
            if (Math.Abs(max - min) < 1e-10) { max = min + 1; }
            double step = (max - min) / bins;
            var edges = new double[bins + 1];
            var counts = new int[bins];
            for (int i = 0; i <= bins; i++) edges[i] = min + i * step;
            foreach (var val in data)
            {
                int idx = (int)((val - min) / step);
                if (idx >= bins) idx = bins - 1;
                if (idx < 0) idx = 0;
                counts[idx]++;
            }
            return (edges, counts);
        }

        private static double Percentile(double[] sorted, double p)
        {
            double idx = (p / 100.0) * (sorted.Length - 1);
            int lo = (int)Math.Floor(idx);
            int hi = (int)Math.Ceiling(idx);
            if (lo == hi) return sorted[lo];
            return sorted[lo] + (idx - lo) * (sorted[hi] - sorted[lo]);
        }
    }

    // What the import found: text columns, non-numeric or missing cells, and malformed rows.
    public class DataQualityReport
    {
        public int TotalRows { get; set; }
        public int UsableRows { get; set; }
        public int[] BadShapeRows { get; set; } = Array.Empty<int>();
        public int[] TextColumns { get; set; } = Array.Empty<int>();
        public ColumnIssue[] Columns { get; set; } = Array.Empty<ColumnIssue>();
        public bool IsClean => BadShapeRows.Length == 0 && TextColumns.Length == 0 &&
                               Columns.All(c => c.NonNumericCount == 0 && c.MissingCount == 0);
    }

    public class ColumnIssue
    {
        public int Index { get; set; }
        public string Name { get; set; }
        public bool IsText { get; set; }
        public int NonNumericCount { get; set; }
        public int MissingCount { get; set; }
        public List<int> ExampleRows { get; } = new();   // 1-based data-row numbers
        public string ExampleValue { get; set; }
    }
}
