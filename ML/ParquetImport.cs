using Parquet;
using Parquet.Schema;
using System;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Threading;
using System.Threading.Tasks;

namespace ArchiAI.ML
{
    // Streams an Apache Parquet file into the CSV form the rest of the studio works with
    // (preparation steps re-read and write CSV files next to the dataset). The file is read one
    // row group at a time, so memory stays bounded even for very large files.
    public static class ParquetImport
    {
        public static bool IsParquet(string path) =>
            string.Equals(Path.GetExtension(path), ".parquet", StringComparison.OrdinalIgnoreCase);

        public static async Task<long> CountRowsAsync(string path, CancellationToken ct = default)
        {
            using var stream = File.OpenRead(path);
            using var reader = await ParquetReader.CreateAsync(stream, cancellationToken: ct);
            long rows = 0;
            for (int g = 0; g < reader.RowGroupCount; g++)
            {
                using var rowGroup = reader.OpenRowGroupReader(g);
                rows += rowGroup.RowCount;
            }
            return rows;
        }

        // Writes the top-level columns to a CSV beside the source file (or in %TEMP% when that
        // folder is read-only). With maxRows set, keeps an evenly spaced sample of about that many rows.
        public static async Task<string> ConvertToCsvAsync(string path, long? maxRows = null,
            IProgress<double> progress = null, CancellationToken ct = default)
        {
            long total = await CountRowsAsync(path, ct);
            long stride = maxRows is long cap && cap > 0 && total > cap ? (long)Math.Ceiling(total / (double)cap) : 1;
            string csvPath = OutputPath(path, stride > 1 ? "_sample" : "");

            using var stream = File.OpenRead(path);
            using var reader = await ParquetReader.CreateAsync(stream, cancellationToken: ct);
            var fields = reader.Schema.Fields.OfType<DataField>().ToArray();   // nested structs/lists are skipped
            if (fields.Length == 0) throw new InvalidDataException("The Parquet file has no flat columns to import.");

            using var writer = new StreamWriter(csvPath, false, new UTF8Encoding(false), 1 << 20);
            await writer.WriteLineAsync(string.Join(",", fields.Select(f => Clean(f.Name))));
            long rowIndex = 0;
            var line = new StringBuilder();
            for (int g = 0; g < reader.RowGroupCount; g++)
            {
                ct.ThrowIfCancellationRequested();
                using var rowGroup = reader.OpenRowGroupReader(g);
                var columns = new Array[fields.Length];
                for (int c = 0; c < fields.Length; c++)
                    columns[c] = (await rowGroup.ReadColumnAsync(fields[c], ct)).Data;
                long rows = rowGroup.RowCount;
                for (long r = 0; r < rows; r++, rowIndex++)
                {
                    if (rowIndex % stride != 0) continue;
                    line.Clear();
                    for (int c = 0; c < columns.Length; c++)
                    {
                        if (c > 0) line.Append(',');
                        line.Append(Format(r < columns[c].Length ? columns[c].GetValue(r) : null));
                    }
                    await writer.WriteLineAsync(line.ToString());
                }
                progress?.Report(total == 0 ? 1 : Math.Min(1, rowIndex / (double)total));
            }
            return csvPath;
        }

        private static string OutputPath(string source, string suffix)
        {
            string name = Path.GetFileNameWithoutExtension(source) + suffix + "_from_parquet.csv";
            string dir = Path.GetDirectoryName(source);
            try
            {
                string probe = Path.Combine(dir, name);
                using (File.Open(probe, FileMode.Create, FileAccess.Write)) { }
                return probe;
            }
            catch (Exception ex) when (ex is UnauthorizedAccessException || ex is IOException)
            {
                string temp = Path.Combine(Path.GetTempPath(), "IBEX-MLStudio");
                Directory.CreateDirectory(temp);
                return Path.Combine(temp, name);
            }
        }

        // Numbers in invariant culture; booleans as 0/1; dates as sortable text; missing values empty.
        // Commas and quotes are removed from text because the studio's CSV reader splits on commas.
        private static string Format(object value) => value switch
        {
            null => "",
            bool b => b ? "1" : "0",
            double d => double.IsFinite(d) ? d.ToString("R", CultureInfo.InvariantCulture) : "",
            float f => float.IsFinite(f) ? f.ToString("R", CultureInfo.InvariantCulture) : "",
            decimal m => m.ToString(CultureInfo.InvariantCulture),
            DateTime t => t.ToString("s", CultureInfo.InvariantCulture),
            DateTimeOffset t => t.ToString("s", CultureInfo.InvariantCulture),
            IFormattable n => n.ToString(null, CultureInfo.InvariantCulture),
            _ => CsvText.Quote(value.ToString()?.Replace('\r', ' ').Replace('\n', ' ').Trim())
        };

        private static string Clean(string text) => (text ?? "").Replace(',', ' ').Replace('"', ' ').Replace('\r', ' ').Replace('\n', ' ').Trim();
    }
}
